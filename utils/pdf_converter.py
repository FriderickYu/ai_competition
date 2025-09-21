# -*- coding: utf-8 -*-
"""
pdf_converter.py
面向 RAG/Embedding 的 PDF 预处理模块（正式接口版本）

设计要点
- 只做：文字层抽取 → 文本清洗 → 分块；不包含 OCR，不输出 Markdown。
- 提供稳定函数接口：
    extract_pages_text(pdf_path, log=True) -> pages, stats
    clean_and_normalize(pages, CleanOptions()) -> pages_clean
    segment_for_embeddings(pages_clean, SegmentOptions(), source_path=None) -> segments, stats
- 不把 JSONL 导出作为对外接口（如需测试，可在上层代码中自行序列化）。
- 修复：重叠切分 overlap 一定生效（内置字符级滑窗，split_text 仅作兜底）。
"""
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import fitz  # PyMuPDF

# 外部工具：仅保留 split_text 作兜底；page_text_layer 用于文字层抽取
from utils.base_tool import split_text
from utils.page_tool import page_text_layer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
class Segment(TypedDict, total=False):
    text: str
    page_from: int
    page_to: int
    char_range: Tuple[int, int]
    meta: Dict[str, Any]


@dataclass
class CleanOptions:
    remove_repeated_header_footer: bool = True  # 高频抬头/页脚剔除
    header_footer_window: int = 3  # 统计页首/页尾行数窗口
    header_footer_ratio: float = 0.7  # 判定阈值（出现比例），默认更严格
    fix_hyphen_break: bool = True  # 连字符断行修复（英文）
    merge_soft_wrap: bool = True  # 段内软换行合并
    strip_extra_spaces: bool = True  # 多余空白/控制符清理
    blacklist_regex_at_head: Tuple[str, ...] = ()  # 额外强制剔除的抬头模式（仅页首）


@dataclass
class SegmentOptions:
    target_chars: int = 1000  # 目标分块长度（按字符）
    min_chars: int = 500  # 太短时尝试与相邻合并
    max_chars: int = 1400  # 兜底最大长度
    overlap_chars: int = 150  # 分块重叠（确保生效）
    allow_cross_page: bool = True


# ---------------------------------------------------------------------------
# 清洗与切分工具
# ---------------------------------------------------------------------------
_CN_TITLE_PAT = re.compile(r'^\s*(第[一二三四五六七八九十0-9]+[章节篇]|[一二三四五六七八九十]+、|[0-9]+\.)')
_LIST_BULLET_PAT = re.compile(r'^\s*([\-•·‣◦]|[0-9]+\)|（[0-9]+）|[（(][一二三四五六七八九十]+[)）]|[①②③④⑤⑥⑦⑧⑨⑩])\s+')


def _normalize_whitespace(text: str) -> str:
    # 保留换行，但压缩连续空白；去除奇怪控制符
    text = text.replace('\\u00a0', ' ').replace('\\u200b', '')
    # 压缩每行内部多空格（中文不插入空格，这里只压缩已有空格）
    lines = [re.sub(r'[ \\t]+', ' ', ln).strip() for ln in text.splitlines()]
    # 合并多余空行至最多 2 个
    out: List[str] = []
    blank_run = 0
    for ln in lines:
        if ln == '':
            blank_run += 1
            if blank_run <= 2:
                out.append('')
        else:
            blank_run = 0
            out.append(ln)
    return '\\n'.join(out).strip()


def _fix_hyphen_break(text: str) -> str:
    # 将行末“字母-”+换行+下一行首字母 合并
    return re.sub(r'([A-Za-z])-\\n([A-Za-z])', r'\\1\\2', text)


def _merge_soft_wrap(text: str) -> str:
    """合并段内软换行：
    - 标题/列表项前保留换行；
    - 行末有句号/问号/叹号/分号/冒号时保留换行；
    - 其它短行尝试与下一行合并。
    """
    out: List[str] = []
    buf: List[str] = []

    def flush():
        if buf:
            out.append(''.join(buf).strip())
            buf.clear()

    lines = text.splitlines()
    for ln in lines:
        if ln == '':
            flush()
            out.append('')
            continue

        # 标题或列表项：换段
        if _CN_TITLE_PAT.match(ln) or _LIST_BULLET_PAT.match(ln):
            flush()
            out.append(ln.strip())
            continue

        # 普通行：与前一行合并
        if not buf:
            buf.append(ln.strip())
        else:
            prev = buf[-1]
            if (not prev.endswith(('。', '！', '？', '.', '!', '?', '；', ';', '：', ':'))
                    and len(prev) < 40):
                buf[-1] = prev + (' ' if re.search(r'[A-Za-z0-9]$', prev) else '') + ln.strip()
            else:
                buf.append('\\n' + ln.strip())

    flush()
    return '\\n'.join(out).strip()


def _char_split_with_overlap(s: str, max_len: int, overlap: int) -> List[str]:
    """字符级滑窗切分：保证 overlap 生效；当 split_text 不支持 overlap 时使用本方法。"""
    s = s.strip()
    if not s:
        return []
    if max_len <= 0:
        return [s]
    if overlap >= max_len:
        overlap = max_len // 4  # 兜底，避免步长<=0
    step = max_len - max(0, overlap)
    out: List[str] = []
    i = 0
    while i < len(s):
        chunk = s[i:i + max_len]
        if not chunk:
            break
        out.append(chunk)
        if i + max_len >= len(s):
            break
        i += step
    return out


def _split_for_embeddings(text: str, opt: SegmentOptions) -> List[str]:
    """基于段落→长度的混合切分，优先使用字符级滑窗确保 overlap 生效"""
    # 先按空行切成段
    parts = [p.strip() for p in re.split(r'\\n{2,}', text) if p.strip()]
    chunks: List[str] = []

    def emit_with_length(p: str):
        p = p.strip()
        if not p:
            return
        if len(p) <= opt.max_chars:
            chunks.append(p)
            return
        # 首选：字符级滑窗（确保 overlap）
        subs = _char_split_with_overlap(p, max_len=opt.target_chars, overlap=opt.overlap_chars)
        if len(subs) > 1:
            chunks.extend([s.strip() for s in subs if s.strip()])
            return
        # 兜底：尝试外部 split_text（有些实现按句切）
        try:
            subs2 = split_text(p, max_length=opt.target_chars, overlap=opt.overlap_chars)
            for s in subs2:
                s = s.strip()
                if s:
                    chunks.append(s)
        except Exception:
            # 最后退化为按句号合并
            sents = re.split(r'(?<=[。！？.!?])', p)
            buf = ''
            for s in sents:
                if len(buf) + len(s) <= opt.target_chars or not buf:
                    buf += s
                else:
                    chunks.append(buf.strip())
                    buf = s
            if buf.strip():
                chunks.append(buf.strip())

    for p in parts:
        if len(p) < opt.min_chars and chunks:
            # 合并到上一个块（尽量避免过短）
            if len(chunks[-1]) + 1 + len(p) <= opt.max_chars:
                chunks[-1] = (chunks[-1] + '\\n' + p).strip()
            else:
                emit_with_length(p)
        else:
            emit_with_length(p)

    return [c for c in chunks if c.strip()]


def extract_pages_text(pdf_path: Path, log: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns:
        pages: List[{'page': int, 'text': str, 'has_text_layer': bool}]
        stats: 处理统计
    """
    t_all = time.perf_counter()
    stats: Dict[str, Any] = dict(
        pages=0,
        pages_text_layer=0,
        pages_empty=0,
        extract_total_ms=0,
        pages_total_ms=0,
        all_total_ms=0,
    )

    doc = fitz.open(pdf_path)
    pages = doc.page_count
    stats["pages"] = pages
    if log:
        logger.info("打开PDF: %s，页数=%d", pdf_path, pages)

    pages_out: List[Dict[str, Any]] = []
    t_pages = time.perf_counter()

    for i in range(pages):
        t = time.perf_counter()
        page = doc.load_page(i)
        text = page_text_layer(page) or ""
        has_text = bool(text.strip())

        extract_ms = int(round((time.perf_counter() - t) * 1000))
        stats["extract_total_ms"] += extract_ms

        if has_text:
            stats["pages_text_layer"] += 1
            if log: logger.info("[第 %d/%d 页] 文字层 %d ms", i + 1, pages, extract_ms)
        else:
            stats["pages_empty"] += 1
            if log: logger.info("[第 %d/%d 页] 文字层为空", i + 1, pages)

        pages_out.append({"page": i + 1, "text": text, "has_text_layer": has_text})

    stats["pages_total_ms"] = int(round((time.perf_counter() - t_pages) * 1000))
    doc.close()
    stats["all_total_ms"] = int(round((time.perf_counter() - t_all) * 1000))

    if log:
        logger.info("逐页处理完成，用时 %d ms（总用时 %d ms）", stats["pages_total_ms"], stats["all_total_ms"])
        logger.info("汇总：文字层页数=%d，空页=%d", stats["pages_text_layer"], stats["pages_empty"])

    return pages_out, stats


def clean_and_normalize(pages: List[Dict[str, Any]], opt: Optional[CleanOptions] = None) -> List[Dict[str, Any]]:
    if opt is None:
        opt = CleanOptions()

    # 统计页首/页尾高频行
    header_counts: Dict[str, int] = {}
    footer_counts: Dict[str, int] = {}
    total_pages = len(pages)
    win = max(1, opt.header_footer_window)

    def _inc(dic: Dict[str, int], line: str):
        if not line.strip():
            return
        dic[line.strip()] = dic.get(line.strip(), 0) + 1

    if opt.remove_repeated_header_footer and total_pages > 1:
        for p in pages:
            lines = [ln.rstrip() for ln in p["text"].splitlines()]
            head = lines[:win]
            tail = lines[-win:] if lines else []
            for ln in head:
                _inc(header_counts, ln)
            for ln in tail:
                _inc(footer_counts, ln)

    # 判定为重复的抬头/页脚集合
    header_rm = {k for k, c in header_counts.items() if c / max(1, total_pages) >= opt.header_footer_ratio}
    footer_rm = {k for k, c in footer_counts.items() if c / max(1, total_pages) >= opt.header_footer_ratio}

    # 扩展黑名单（仅页首）
    blacklist_res = [re.compile(pat) for pat in opt.blacklist_regex_at_head]

    cleaned: List[Dict[str, Any]] = []
    for p in pages:
        txt = p["text"]

        # 去抬头/页脚（只在页首/页尾窗口中剔除）
        if opt.remove_repeated_header_footer and (header_rm or footer_rm or blacklist_res):
            lines = [ln.rstrip() for ln in txt.splitlines()]
            head = lines[:win]
            body = lines[win:len(lines) - win] if len(lines) > 2 * win else []
            tail = lines[-win:] if len(lines) > win else lines[-len(lines):]

            # 黑名单匹配（仅页首）
            head = [ln for ln in head if ln.strip() not in header_rm and not any(rx.search(ln) for rx in blacklist_res)]
            tail = [ln for ln in tail if ln.strip() not in footer_rm]

            txt = '\\n'.join([*head, *body, *tail])

        if opt.fix_hyphen_break:
            txt = _fix_hyphen_break(txt)
        if opt.merge_soft_wrap:
            txt = _merge_soft_wrap(txt)
        if opt.strip_extra_spaces:
            txt = _normalize_whitespace(txt)

        cleaned.append({**p, "text": txt})

    return cleaned


def segment_for_embeddings(pages: List[Dict[str, Any]], opt: Optional[SegmentOptions] = None,
                           source_path: Optional[Path] = None) -> Tuple[List[Segment], Dict[str, Any]]:
    if opt is None:
        opt = SegmentOptions()

    segments: List[Segment] = []
    merged_count = 0

    def _append_seg(text: str, p_from: int, p_to: int):
        if not text or not text.strip():
            return
        seg: Segment = {
            "text": text.strip(),
            "page_from": p_from,
            "page_to": p_to,
            "meta": {
                "source_path": str(source_path) if source_path else None,
                "estimated_chars": len(text),
            }
        }
        segments.append(seg)

    i = 0
    while i < len(pages):
        # 收集一个或多个页，按长度合并
        cur_texts: List[str] = []
        p_from = pages[i]["page"]
        p_to = p_from

        cur_texts.append(pages[i]["text"])
        cur_len = len(pages[i]["text"])

        # 如允许跨页且太短，则向后合并
        j = i + 1
        while opt.allow_cross_page and cur_len < opt.min_chars and j < len(pages):
            cur_texts.append(pages[j]["text"])
            cur_len += len(pages[j]["text"])
            p_to = pages[j]["page"]
            j += 1
            merged_count += 1

        # 对合并后的文本做细分
        merged_text = '\\n\\n'.join([t for t in cur_texts if t.strip()])
        if merged_text.strip():
            chunks = _split_for_embeddings(merged_text, opt)
            for ck in chunks:
                _append_seg(ck, p_from, p_to)

        i = max(i + 1, j)

    stats = {
        "segments_count": len(segments),
        "merged_across_pages_segments": merged_count,
    }
    return segments, stats
