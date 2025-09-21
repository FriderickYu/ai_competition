# 页面级处理工具

import numpy as np
import io
import fitz
from PIL import Image
from typing import List


def render_page_to_image(page, zoom: float = 2.0) -> Image.Image:
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img_bytes = pix.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))


def page_text_layer(page) -> str:
    return page.get_text("text") or ""


def ocr_image_to_lines(img: Image.Image, ocr) -> List[str]:
    arr = np.array(img)
    result = ocr(arr)
    res = result[0] if isinstance(result, tuple) and len(result) == 2 else result
    lines = []
    if res:
        for item in res:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                t = item[1]
                if t:
                    lines.append(t.strip())
    return lines