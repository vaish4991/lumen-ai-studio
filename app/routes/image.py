"""Image Intelligence routes (OCR + AI Vision)."""

from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.analysis import Analysis
from app.models.document import Document
from app.models.user import User
from app.services.ai_service import AIProviderError, AIRateLimitError, MissingAPIKeyError, ai_service
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.embedding_service import index_document_chunks
from app.services.ocr_service import (
    ALLOWED_IMAGE_EXTENSIONS,
    MIME_MAP,
    analyze_image_intelligence,
)
from app.services.pdf_service import save_validated_upload
from app.services.rate_limit import enforce_ai_rate_limit

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class ImageAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


@router.get("/image", response_class=HTMLResponse)
async def image_page(
    request: Request,
    id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    images = (
        db.query(Document)
        .filter(Document.user_id == user.id, Document.file_type == "image")
        .order_by(Document.uploaded_at.desc())
        .limit(20)
        .all()
    )
    selected_image = None
    selected_analysis = None
    if id is not None:
        selected_image = (
            db.query(Document)
            .filter(
                Document.id == id,
                Document.user_id == user.id,
                Document.file_type == "image",
            )
            .first()
        )
        if selected_image:
            selected_analysis = (
                db.query(Analysis)
                .filter(Analysis.document_id == selected_image.id, Analysis.user_id == user.id)
                .order_by(Analysis.created_at.desc())
                .first()
            )

    return templates.TemplateResponse(
        request,
        "image.html",
        {
            "user": user,
            "active_page": "image",
            "images": images,
            "selected_image": selected_image,
            "selected_analysis": selected_analysis,
        },
    )


@router.get("/api/image/preview/{document_id}")
async def api_image_preview(
    document_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    doc = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user.id,
            Document.file_type == "image",
        )
        .first()
    )
    if not doc or not Path(doc.file_path).exists():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(doc.file_path)


@router.post("/api/image/analyze")
async def api_analyze_image(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    dest_path, original_name, _ext, size = await save_validated_upload(
        file=file,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        user_id=user.id,
    )

    doc_row = Document(
        user_id=user.id,
        title=original_name[:255],
        file_name=original_name,
        file_type="image",
        file_path=str(dest_path),
        file_size=size,
        page_count=1,
        processing_status="processing",
    )
    db.add(doc_row)
    db.commit()
    db.refresh(doc_row)

    try:
        result = await run_in_threadpool(
            analyze_image_intelligence,
            image_path=dest_path,
            custom_prompt=prompt,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        doc_row.processing_status = "failed"
        doc_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        doc_row.processing_status = "failed"
        doc_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        doc_row.processing_status = "failed"
        doc_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=502, detail=str(exc))

    extracted_text = (
        f"Image Description:\n{result.get('image_description', '')}\n\n"
        f"Extracted Text:\n{result.get('extracted_text', '')}\n\n"
        f"Insights:\n{result.get('diagram_or_chart_insights', '')}"
    ).strip()

    doc_row.title = (result.get("title") or original_name)[:255]
    doc_row.extracted_text = extracted_text
    doc_row.pages_json = [{"page_number": 1, "text": extracted_text}]
    doc_row.processing_status = "completed"

    analysis_row = Analysis(
        user_id=user.id,
        document_id=doc_row.id,
        analysis_type="image",
        summary=result.get("image_description", ""),
        key_points=result.get("key_takeaways", []),
        detailed_analysis=result,
        metadata_json={"image_type": result.get("image_type", "image")},
    )
    db.add(analysis_row)
    db.commit()
    db.refresh(analysis_row)

    await run_in_threadpool(
        index_document_chunks,
        db=db,
        document_id=doc_row.id,
        pages=doc_row.pages_json,
        provider_override=user.preferred_provider,
    )

    return {
        "document_id": doc_row.id,
        "title": doc_row.title,
        "preview_url": f"/api/image/preview/{doc_row.id}",
        "analysis": result,
    }


@router.post("/api/image/{document_id}/ask")
def api_ask_image(
    request: Request,
    document_id: int,
    payload: ImageAskRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    doc = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user.id,
            Document.file_type == "image",
        )
        .first()
    )
    if not doc or not Path(doc.file_path).exists():
        raise HTTPException(status_code=404, detail="Image not found.")

    path = Path(doc.file_path)
    mime = MIME_MAP.get(path.suffix.lower(), "image/png")
    try:
        answer = ai_service.analyze_image(
            image_bytes=path.read_bytes(),
            mime_type=mime,
            prompt=payload.question,
            system_instruction=(
                "You are LUMEN Image Intelligence. Answer the user's question based strictly "
                "on what is visible in the image and its extracted text."
            ),
            json_mode=False,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return {"answer": answer}
