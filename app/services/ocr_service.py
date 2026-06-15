import os
import tempfile
from functools import lru_cache

import easyocr
import fitz
from PIL import Image

from app.config import get_settings


@lru_cache
def get_ocr_reader() -> easyocr.Reader:
    settings = get_settings()
    return easyocr.Reader(settings.ocr_language_list)


def ocr_image_to_text(image_path: str) -> str:
    try:
        results = get_ocr_reader().readtext(image_path, detail=0)
        return "\n".join(results).strip()
    except Exception as e:
        raise RuntimeError(f"EasyOCR 识别失败：{image_path}，错误：{e}") from e


def _ocr_page_image(page: fitz.Page, dpi: int) -> str:
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_path = tmp.name
    try:
        img.save(temp_path)
        return ocr_image_to_text(temp_path)
    finally:
        os.remove(temp_path)


def pdf_to_text(pdf_path: str, dpi: int | None = None) -> str:
    settings = get_settings()
    render_dpi = dpi or settings.ocr_pdf_dpi
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"打开 PDF 失败：{pdf_path}，错误：{e}") from e

    parts: list[str] = []
    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text().strip()
            if len(text) < 20:
                text = _ocr_page_image(page, render_dpi)
            if text:
                parts.append(text)
    finally:
        doc.close()

    return "\n".join(parts).strip()
