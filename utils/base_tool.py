import re
from typing import List


def strip_markdown(md: str) -> str:
    """轻量清洗：去代码块、链接语法、标题/列表标记、多余空白。"""
    md = re.sub(r"```.*?```", "", md, flags=re.S)
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)
    md = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", md)
    md = re.sub(r"[*_`]+", "", md)
    md = re.sub(r"^#{1,6}\s*", "", md, flags=re.M)
    md = re.sub(r"^\s*([-+*]|\d+\.)\s+", "", md, flags=re.M)
    md = md.replace("|", " ")
    md = re.sub(r"[ \t]+", " ", md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md


def split_text(text: str, max_chars: int = 1800, overlap: int = 150) -> List[str]:
    """按长度切块，带重叠，便于后续向量化。"""
    chunks = []
    n, i = len(text), 0
    while i < n:
        j = min(i + max_chars, n)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(j - overlap, i + 1)
    return chunks
