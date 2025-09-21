from pathlib import Path

import logging
import time
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

from utils.pdf_converter import (
    extract_pages_text, clean_and_normalize, segment_for_embeddings,
    CleanOptions, SegmentOptions
)

# ------------------------- 日志设置 -------------------------
logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


# ------------------------- 小工具：文本与切分 -------------------------
def _normalize_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip()


def _chunk_by_tokens(tokenizer, text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """按 token 限制切分（带重叠）"""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return [text]
    chunks = []
    stride = max(max_tokens - overlap_tokens, 1)
    for start in range(0, len(ids), stride):
        window = ids[start:start + max_tokens]
        if not window:
            break
        chunks.append(tokenizer.decode(window, skip_special_tokens=True))
        if start + max_tokens >= len(ids):
            break
    return chunks


# ------------------------- 段落准备（含计时与日志） -------------------------
def prepare_segments(
        pdf: Path,
        *,
        min_chars: int = 50,
        seg_target_chars: int = 1000,
        seg_overlap_chars: int = 150,
        seg_min_chars: int = 500,
        seg_max_chars: int = 1400,
) -> Tuple[List[str], List[str], List[dict], str]:
    """
    从 PDF 得到清洗与分块后的段落文本。
    Returns:
        ids:   每段的稳定 id（doc_id-page_from-page_to-idx）
        texts: 段落纯文本
        metas: 段落元数据（含页码、source 等）
        doc_id: 文档 id（文件名去扩展名）
    """
    assert pdf.exists(), f"PDF 不存在: {pdf}"
    doc_id = pdf.stem

    t0 = time.perf_counter()
    pages, _ = extract_pages_text(pdf, log=False)
    t1 = time.perf_counter()
    pages = clean_and_normalize(pages, CleanOptions())
    t2 = time.perf_counter()
    segs, _ = segment_for_embeddings(
        pages,
        SegmentOptions(
            target_chars=seg_target_chars,
            min_chars=seg_min_chars,
            max_chars=seg_max_chars,
            overlap_chars=seg_overlap_chars,
            allow_cross_page=True
        ),
        source_path=pdf
    )
    t3 = time.perf_counter()

    logger.info("prepare_segments: pages=%d, segs=%d, open=%.1fms, clean=%.1fms, segment=%.1fms",
                len(pages), len(segs),
                (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)

    ids: List[str] = []
    texts: List[str] = []
    metas: List[dict] = []

    kept = 0
    for idx, s in enumerate(segs):
        text = _normalize_text(s.get("text", ""))
        if len(text) < min_chars:
            continue
        kept += 1
        seg_id = f"{doc_id}-{s.get('page_from')}-{s.get('page_to')}-{idx}"
        ids.append(seg_id)
        texts.append(text)
        metas.append(s.get("meta", {}) | {"page_from": s.get("page_from"), "page_to": s.get("page_to")})

    logger.info("prepare_segments: kept=%d (min_chars=%d), dropped=%d",
                kept, min_chars, len(segs) - kept)

    return ids, texts, metas, doc_id


# ------------------------- 编码器（BGE Dense + ColBERT-style，含计时与日志） -------------------------
@dataclass
class BGEColBERTEncoder:
    model_name: str = "BAAI/bge-m3"
    device: Optional[str] = None
    batch_size: int = 32
    # query instruction 仅用于 dense（BGE 推荐做法）
    use_query_instruction: bool = True
    instruction_zh: str = "为这个句子生成表示以用于检索："

    def __post_init__(self):
        t0 = time.perf_counter()
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)
        self.model.eval().to(self.device)
        t1 = time.perf_counter()
        logger.info("BGEColBERTEncoder: model=%s, device=%s, load=%.1fms",
                    self.model_name, self.device, (t1 - t0) * 1000)

    # -------- Dense 路（句向量） --------
    def _prep_dense_inputs(self, texts: List[str]):
        if self.use_query_instruction and self.instruction_zh:
            texts = [self.instruction_zh + t for t in texts]
        return self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=512, return_tensors="pt"
        )

    @torch.no_grad()
    def encode_dense(self, texts: List[str]) -> np.ndarray:
        """mean-pooling + L2 norm，建议用 cosine 召回"""
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        t0 = time.perf_counter()
        out_list = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch = self._prep_dense_inputs(batch_texts)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            last_hidden = outputs.last_hidden_state  # [B, L, H]
            attn_mask = batch["attention_mask"].unsqueeze(-1)  # [B, L, 1]
            masked = last_hidden * attn_mask
            sum_vec = masked.sum(dim=1)  # [B, H]
            lengths = attn_mask.sum(dim=1).clamp(min=1)
            emb = sum_vec / lengths
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)  # L2
            out_list.append(emb.cpu().numpy())
        dense = np.vstack(out_list)
        t1 = time.perf_counter()
        logger.info("encode_dense: texts=%d, dim=%d, time=%.1fms",
                    len(texts), dense.shape[1] if dense.size else 0, (t1 - t0) * 1000)
        return dense

    @torch.no_grad()
    def encode_query_dense(self, text: str) -> np.ndarray:
        return self.encode_dense([text])[0]

    # -------- ColBERT 路（逐 token 向量） --------
    @torch.no_grad()
    def encode_colbert(
            self,
            texts: List[str],
            *,
            max_tokens: int = 512,
            colbert_max_tokens: int = 180,
            proj_dim: Optional[int] = None,
    ) -> List[np.ndarray]:
        """
        返回 list[np.ndarray]，每个元素形如 [Ti, D]：
            - 先按 tokenizer 截断到 max_tokens
            - 逐 token L2 归一化
            - 可选一次性线性投影到 proj_dim（默认不投影）；
              若要严格 ColBERT，需要加载训练好的投影层，这里提供工程化近似版。
        """
        if not texts:
            return []
        t0 = time.perf_counter()
        tok_arrays: List[np.ndarray] = []
        # 可选：预构造随机正交投影（工程近似；生产建议用训练好的 projection）
        W = None
        if proj_dim is not None:
            D = self.model.config.hidden_size
            if proj_dim < D:
                W = torch.empty(D, proj_dim, device=self.device)
                torch.nn.init.orthogonal_(W)

        total_tokens = 0
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            enc = self.tokenizer(
                batch_texts, padding=True, truncation=True,
                max_length=max_tokens, return_tensors="pt", add_special_tokens=True
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            outputs = self.model(**enc)
            H = outputs.last_hidden_state  # [B, L, H]
            masks = enc["attention_mask"].bool()  # [B, L]
            for b in range(H.size(0)):
                valid = H[b][masks[b]]  # [L_valid, H]
                if W is not None:
                    valid = valid @ W  # [L_valid, D’]
                valid = valid[:colbert_max_tokens]
                total_tokens += valid.size(0)
                valid = torch.nn.functional.normalize(valid, p=2, dim=1)  # 逐 token L2
                tok_arrays.append(valid.cpu().numpy())
        t1 = time.perf_counter()
        logger.info("encode_colbert: texts=%d, avg_T=%.1f, dim=%d, time=%.1fms",
                    len(texts),
                    (total_tokens / max(1, len(tok_arrays))),
                    tok_arrays[0].shape[1] if tok_arrays else 0,
                    (t1 - t0) * 1000)
        return tok_arrays

    @torch.no_grad()
    def encode_query_colbert(self, text: str, *, max_tokens: int = 128, proj_dim: Optional[int] = None) -> np.ndarray:
        """用于查询侧：返回 [Tq, D] 的逐 token 向量（已归一化）"""
        arr_list = self.encode_colbert([text], max_tokens=max_tokens, proj_dim=proj_dim)
        return arr_list[0]

    # -------- MaxSim 打分工具（方便你在重排时直接用） --------
    @staticmethod
    def colbert_maxsim_score(q_tok: np.ndarray, d_tok: np.ndarray) -> float:
        """
        q_tok: [Tq, D] 查询 token 向量（已 L2）
        d_tok: [Td, D] 文档 token 向量（已 L2）
        score = sum_i max_j <q_i, d_j>
        """
        sims = q_tok @ d_tok.T  # [Tq, Td]
        return float(sims.max(axis=1).sum())


# ------------------------- 一键函数：PDF → 向量（含计时与日志） -------------------------
def embed_pdf(
        pdf: Path,
        encoder: Optional[BGEColBERTEncoder] = None,
        min_chars: int = 50,
        seg_target_chars: int = 1000,
        seg_overlap_chars: int = 150,
        seg_min_chars: int = 500,
        seg_max_chars: int = 1400,
        # token 切分参数（用于兜底避免超限）
        max_tokens: int = 512,
        overlap_tokens: int = 64,
        # ColBERT 参数
        colbert_max_tokens: int = 180,
        colbert_proj_dim: Optional[int] = None,
        # 模型配置（当 encoder=None 时生效）
        model_name: str = "../bge-base-zh-v1.5",
        device: Optional[str] = None,
        batch_size: int = 32,
) -> Dict[str, object]:
    """
    返回：
      {
        'doc_id': str,
        'ids': List[str],
        'texts': List[str],
        'dense': np.ndarray [N, D],
        'colbert': List[np.ndarray[Ti, D]],
        'metas': List[dict],
        'timing': Dict[str, float]   # 各阶段用时（毫秒）
      }
    """
    t0 = time.perf_counter()
    ids, texts, metas, doc_id = prepare_segments(
        pdf,
        min_chars=min_chars,
        seg_target_chars=seg_target_chars,
        seg_overlap_chars=seg_overlap_chars,
        seg_min_chars=seg_min_chars,
        seg_max_chars=seg_max_chars,
    )
    t1 = time.perf_counter()
    logger.info("embed_pdf: segments=%d (doc_id=%s)", len(texts), doc_id)

    if encoder is None:
        encoder = BGEColBERTEncoder(model_name=model_name, device=device, batch_size=batch_size)

    # 兜底 token 级重切分（保持 id 对齐：对每个段的每个 chunk 附加 -j）
    t2 = time.perf_counter()
    if len(texts) > 0:
        tokenizer = encoder.tokenizer
        new_ids, new_texts, new_metas = [], [], []
        for sid, txt, meta in zip(ids, texts, metas):
            chunks = _chunk_by_tokens(tokenizer, txt, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
            for j, ck in enumerate(chunks):
                new_ids.append(f"{sid}-{j}")
                new_texts.append(ck)
                new_metas.append(meta)
        ids, texts, metas = new_ids, new_texts, new_metas
    t3 = time.perf_counter()
    logger.info("embed_pdf: token_chunking=%.1fms, after_chunks=%d",
                (t3 - t2) * 1000, len(texts))

    # 编码
    t4 = time.perf_counter()
    dense = encoder.encode_dense(texts)
    t5 = time.perf_counter()
    colbert = encoder.encode_colbert(
        texts, max_tokens=max_tokens, colbert_max_tokens=colbert_max_tokens, proj_dim=colbert_proj_dim
    )
    t6 = time.perf_counter()

    timing = {
        "prepare_segments_ms": (t1 - t0) * 1000,
        "token_chunking_ms": (t3 - t2) * 1000,
        "encode_dense_ms": (t5 - t4) * 1000,
        "encode_colbert_ms": (t6 - t5) * 1000,
        "total_ms": (t6 - t0) * 1000,
    }
    logger.info("embed_pdf timing(ms): %s", {k: round(v, 1) for k, v in timing.items()})

    return {
        "doc_id": doc_id,
        "ids": ids,
        "texts": texts,
        "dense": dense,
        "colbert": colbert,
        "metas": metas,
        "timing": timing,
    }


# pdf_path = Path("../datasets/doc1_ch.pdf")
# enc = BGEColBERTEncoder(model_name="../bge-base-zh-v1.5", batch_size=32)
# t0 = time.perf_counter()
# ids, texts, metas, doc_id = prepare_segments(pdf_path)
# dense_vecs = enc.encode_dense(texts)
# t1 = time.perf_counter()
# logger.info("Dense vector demo: doc_id=%s, segments=%d, dense_dim=%d, time=%.1fms",
#             doc_id, len(texts), dense_vecs.shape[1] if dense_vecs.size else 0, (t1 - t0) * 1000)

# t0 = time.perf_counter()
# ids, texts, metas, doc_id = prepare_segments(pdf_path)
# dense_vecs = enc.encode_dense(texts)
# t1 = time.perf_counter()
# logger.info("Colbert demo: doc_id=%s, segments=%d, dense_dim=%d, time=%.1fms",
#             doc_id, len(texts), dense_vecs.shape[1] if dense_vecs.size else 0, (t1 - t0) * 1000)
