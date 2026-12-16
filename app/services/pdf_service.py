"""Document upload validation and text extraction for PDF, DOCX, and TXT."""

import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile, status

from app.config import settings


ALLOWED_DOC_EXTENSIONS = {".pdf", ".docx", ".txt"}


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and produce a safe filename."""
    base = os.path.basename(filename or "document")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:180] or "document"


async def save_validated_upload(
    file: UploadFile,
    allowed_extensions: set[str],
    user_id: int,
) -> tuple[Path, str, str, int]:
    """Validate extension and size, then save upload safely under user directory."""
    original_name = sanitize_filename(file.filename or "upload")
    ext = Path(original_name).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(allowed_extensions))}",
        )

    content = await file.read()
    size = len(content)
    if size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if size > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    user_dir = settings.upload_path / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}_{original_name}"
    dest_path = (user_dir / unique_name).resolve()

    # Path traversal guard
    if not str(dest_path).startswith(str(user_dir.resolve())):
        raise HTTPException(status_code=400, detail="Invalid file path.")

    dest_path.write_bytes(content)
    return dest_path, original_name, ext.lstrip("."), size


def extract_document_text(file_path: Path, file_type: str) -> dict[str, Any]:
    """Extract page-by-page text from PDF, DOCX, or TXT with OCR fallback for scanned PDFs."""
    ft = file_type.lower().lstrip(".")
    if ft == "pdf":
        return _extract_pdf(file_path)
    if ft == "docx":
        return _extract_docx(file_path)
    if ft == "txt":
        return _extract_txt(file_path)
    raise ValueError(f"Unsupported document type: {file_type}")


def _extract_pdf(file_path: Path) -> dict[str, Any]:
    import fitz  # PyMuPDF

    pages: list[dict[str, Any]] = []
    ocr_used = False

    try:
        doc = fitz.open(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not open PDF (file may be corrupt or encrypted): {exc}") from exc

    try:
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()

            # Fallback to pdfplumber if PyMuPDF extracted very little text
            if len(text) < 30:
                try:
                    import pdfplumber
                    with pdfplumber.open(str(file_path)) as plumber_pdf:
                        if idx - 1 < len(plumber_pdf.pages):
                            plumber_text = (plumber_pdf.pages[idx - 1].extract_text() or "").strip()
                            if len(plumber_text) > len(text):
                                text = plumber_text
                except Exception:
                    pass

            # OCR fallback for scanned PDF pages if tesseract is available
            if len(text) < 25:
                ocr_text = _ocr_pdf_page(page)
                if ocr_text:
                    text = ocr_text
                    ocr_used = True

            pages.append({"page_number": idx, "text": text})
    finally:
        doc.close()

    full_text = "\n\n".join(
        f"[Page {p['page_number']}]\n{p['text']}" for p in pages if p["text"]
    )
    return {
        "page_count": len(pages),
        "pages": pages,
        "full_text": full_text,
        "ocr_used": ocr_used,
    }


def _ocr_pdf_page(fitz_page) -> str:
    try:
        import pytesseract
        from PIL import Image
        import io

        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        pix = fitz_page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return (pytesseract.image_to_string(img) or "").strip()
    except Exception:
        return ""


def _extract_docx(file_path: Path) -> dict[str, Any]:
    from docx import Document as DocxDocument

    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc

    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)

    full_text = "\n\n".join(paragraphs)
    # Paginate logically (~3000 chars per virtual page) for consistent citation UI
    pages = _paginate_plain_text(full_text)
    return {
        "page_count": len(pages),
        "pages": pages,
        "full_text": full_text,
        "ocr_used": False,
    }


def _extract_txt(file_path: Path) -> dict[str, Any]:
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")

    text = text.strip()
    pages = _paginate_plain_text(text)
    return {
        "page_count": len(pages),
        "pages": pages,
        "full_text": text,
        "ocr_used": False,
    }


def _paginate_plain_text(text: str, chars_per_page: int = 3000) -> list[dict[str, Any]]:
    if not text:
        return [{"page_number": 1, "text": ""}]
    pages = []
    for i in range(0, len(text), chars_per_page):
        pages.append(
            {"page_number": len(pages) + 1, "text": text[i : i + chars_per_page]}
        )
    return pages
