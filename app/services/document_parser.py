import os
from dataclasses import dataclass, field
from typing import List

from docx import Document as DocxDocument
from langchain_core.documents import Document

from app.services.ocr_service import ocr_image_to_text, pdf_to_text

SUPPORTED_EXTENSIONS = (
    ".doc",
    ".docx",
    ".txt",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class LoadResult:
    documents: List[Document] = field(default_factory=list)
    parsed_files: List[str] = field(default_factory=list)
    failed_files: List[dict] = field(default_factory=list)


def parse_word_with_win32(file_path: str) -> str:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    word = None
    doc = None
    try:
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(file_path)
        return doc.Content.Text
    except Exception as e:
        raise RuntimeError(f"Word 解析失败：{file_path}，错误：{e}") from e
    finally:
        if doc is not None:
            try:
                doc.Close()
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def parse_file(file_path: str) -> Document:
    ext = os.path.splitext(file_path)[-1].lower()
    file_name = os.path.basename(file_path)

    if ext == ".docx":
        doc = DocxDocument(file_path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext == ".doc":
        text = parse_word_with_win32(file_path)
    elif ext == ".txt":
        text = None
        for enc in ("utf-8", "gbk", "gb2312", "ansi"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    text = f.read()
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise RuntimeError(f"无法识别文件编码：{file_path}")
    elif ext == ".pdf":
        text = pdf_to_text(file_path)
    elif ext in IMAGE_EXTENSIONS:
        text = ocr_image_to_text(file_path)
    else:
        raise ValueError(f"不支持的文件类型：{ext}")

    if not text or not text.strip():
        raise ValueError(f"文件内容为空：{file_path}")

    return Document(
        page_content=text,
        metadata={
            "source": file_path,
            "file_name": file_name,
            "file_type": ext.lstrip("."),
        },
    )


def load_documents_from_folder(folder_path: str) -> LoadResult:
    result = LoadResult()
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"文件夹不存在：{folder_path}")

    for root, _, files in os.walk(folder_path):
        for file in files:
            if not file.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            file_path = os.path.join(root, file)
            try:
                result.documents.append(parse_file(file_path))
                result.parsed_files.append(file_path)
            except Exception as e:
                result.failed_files.append({"path": file_path, "error": str(e)})
    return result
