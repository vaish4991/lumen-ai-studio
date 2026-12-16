"""Research Paper Intelligence & Cross-Document Intelligence routes."""

from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.analysis import Analysis
from app.models.document import Document
from app.models.user import User
from app.models.video import Video
from app.services.ai_service import AIProviderError, AIRateLimitError, MissingAPIKeyError
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.embedding_service import index_document_chunks
from app.services.pdf_service import (
    ALLOWED_DOC_EXTENSIONS,
    extract_document_text,
    save_validated_upload,
)
from app.services.rate_limit import enforce_ai_rate_limit
from app.services.research_service import (
    analyze_research_document,
    compare_multiple_sources,
)
from app.services.video_service import generate_project_ideas, translate_analysis_content

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class CompareSourcesRequest(BaseModel):
    document_ids: list[int] = Field(default_factory=list)
    video_ids: list[int] = Field(default_factory=list)
    question: str = Field(..., min_length=3, max_length=1000)


class TranslateDocRequest(BaseModel):
    language: str = Field(..., pattern="^(English|Hindi|Marathi|english|hindi|marathi)$")


@router.get("/research", response_class=HTMLResponse)
async def research_page(
    request: Request,
    id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    documents = (
        db.query(Document)
        .filter(Document.user_id == user.id, Document.file_type != "image")
        .order_by(Document.uploaded_at.desc())
        .limit(25)
        .all()
    )
    videos = (
        db.query(Video)
        .filter(Video.user_id == user.id)
        .order_by(Video.created_at.desc())
        .limit(20)
        .all()
    )
    selected_doc = None
    selected_analysis = None
    if id is not None:
        selected_doc = (
            db.query(Document)
            .filter(Document.id == id, Document.user_id == user.id)
            .first()
        )
        if selected_doc:
            selected_analysis = (
                db.query(Analysis)
                .filter(Analysis.document_id == selected_doc.id, Analysis.user_id == user.id)
                .order_by(Analysis.created_at.desc())
                .first()
            )

    return templates.TemplateResponse(
        request,
        "research.html",
        {
            "user": user,
            "active_page": "research",
            "documents": documents,
            "videos": videos,
            "selected_doc": selected_doc,
            "selected_analysis": selected_analysis,
        },
    )


@router.post("/api/research/upload", status_code=status.HTTP_201_CREATED)
async def api_upload_research(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    dest_path, original_name, file_type, size = await save_validated_upload(
        file=file,
        allowed_extensions=ALLOWED_DOC_EXTENSIONS,
        user_id=user.id,
    )

    try:
        extracted = await run_in_threadpool(extract_document_text, dest_path, file_type)
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    if not extracted["full_text"].strip():
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=(
                "No readable text could be extracted from this file. "
                "If it is a scanned PDF, ensure Tesseract OCR is installed or upload a text-based PDF."
            ),
        )

    doc_row = Document(
        user_id=user.id,
        title=(title or original_name)[:255],
        file_name=original_name,
        file_type=file_type,
        file_path=str(dest_path),
        file_size=size,
        page_count=extracted["page_count"],
        extracted_text=extracted["full_text"],
        pages_json=extracted["pages"],
        processing_status="extracted",
    )
    db.add(doc_row)
    db.commit()
    db.refresh(doc_row)

    chunk_count = await run_in_threadpool(
        index_document_chunks,
        db=db,
        document_id=doc_row.id,
        pages=extracted["pages"],
        provider_override=user.preferred_provider,
    )

    return {
        "document": {
            "id": doc_row.id,
            "title": doc_row.title,
            "file_name": doc_row.file_name,
            "file_type": doc_row.file_type,
            "file_size": doc_row.file_size,
            "page_count": doc_row.page_count,
            "ocr_used": extracted["ocr_used"],
            "chunk_count": chunk_count,
            "processing_status": doc_row.processing_status,
        }
    }


@router.post("/api/research/analyze/{document_id}")
def api_analyze_research(
    request: Request,
    document_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    doc_row = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == user.id)
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=404, detail="Document not found.")

    doc_row.processing_status = "processing"
    db.commit()

    try:
        ai_data = analyze_research_document(
            title=doc_row.title,
            full_text=doc_row.extracted_text,
            page_count=doc_row.page_count,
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

    sections = ai_data.get("sections", {}) if isinstance(ai_data, dict) else {}
    extraction = ai_data.get("extraction", {}) if isinstance(ai_data, dict) else {}
    key_points = [
        f.get("finding", "")
        for f in extraction.get("top_5_findings", [])
        if isinstance(f, dict) and f.get("finding")
    ]

    analysis_row = Analysis(
        user_id=user.id,
        document_id=doc_row.id,
        analysis_type="research",
        summary=sections.get("research_paper_overview", ""),
        key_points=key_points,
        detailed_analysis=ai_data,
        metadata_json={"page_count": doc_row.page_count, "file_type": doc_row.file_type},
        knowledge_graph_json=ai_data.get("knowledge_graph", {}),
    )
    doc_row.processing_status = "completed"
    db.add(analysis_row)
    db.commit()
    db.refresh(analysis_row)

    return {
        "document_id": doc_row.id,
        "title": doc_row.title,
        "page_count": doc_row.page_count,
        "analysis_id": analysis_row.id,
        "analysis": ai_data,
    }


@router.get("/api/research/{document_id}")
async def api_get_research(
    document_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    doc_row = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == user.id)
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=404, detail="Document not found.")

    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.document_id == doc_row.id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    return {
        "document": {
            "id": doc_row.id,
            "title": doc_row.title,
            "file_name": doc_row.file_name,
            "file_type": doc_row.file_type,
            "page_count": doc_row.page_count,
            "processing_status": doc_row.processing_status,
            "extracted_text": doc_row.extracted_text,
            "uploaded_at": doc_row.uploaded_at.isoformat(),
        },
        "analysis": analysis_row.detailed_analysis if analysis_row else None,
        "translations": analysis_row.translations_json if analysis_row else {},
        "analysis_id": analysis_row.id if analysis_row else None,
    }


@router.post("/api/research/{document_id}/translate")
def api_translate_research(
    request: Request,
    document_id: int,
    payload: TranslateDocRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.document_id == document_id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    if not analysis_row:
        raise HTTPException(status_code=404, detail="Research analysis not found.")

    lang_key = payload.language.strip().title()
    existing = dict(analysis_row.translations_json or {})
    if lang_key in existing:
        return existing[lang_key]

    try:
        translated = translate_analysis_content(
            summary=analysis_row.summary,
            key_points=analysis_row.key_points or [],
            target_language=lang_key,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    existing[lang_key] = translated
    analysis_row.translations_json = existing
    db.commit()
    return translated


@router.post("/api/research/{document_id}/projects")
def api_research_projects(
    request: Request,
    document_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    doc_row = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == user.id)
        .first()
    )
    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.document_id == document_id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    if not doc_row or not analysis_row:
        raise HTTPException(status_code=404, detail="Research analysis not found.")

    extraction = analysis_row.detailed_analysis.get("extraction", {})
    concepts = extraction.get("algorithms_used", []) + analysis_row.key_points
    try:
        projects = generate_project_ideas(
            title=doc_row.title,
            summary=analysis_row.summary,
            key_concepts=concepts,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"projects": projects}


@router.post("/api/research/compare")
def api_compare_sources(
    request: Request,
    payload: CompareSourcesRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    sources = []

    if payload.document_ids:
        docs = (
            db.query(Document)
            .filter(Document.user_id == user.id, Document.id.in_(payload.document_ids))
            .all()
        )
        for d in docs:
            ana = (
                db.query(Analysis)
                .filter(Analysis.document_id == d.id, Analysis.user_id == user.id)
                .first()
            )
            sources.append(
                {
                    "type": "document",
                    "title": d.title,
                    "summary": ana.summary if ana else "",
                    "excerpt": d.extracted_text[:3500],
                }
            )

    if payload.video_ids:
        vids = (
            db.query(Video)
            .filter(Video.user_id == user.id, Video.id.in_(payload.video_ids))
            .all()
        )
        for v in vids:
            ana = (
                db.query(Analysis)
                .filter(Analysis.video_id == v.id, Analysis.user_id == user.id)
                .first()
            )
            sources.append(
                {
                    "type": "video",
                    "title": v.title,
                    "summary": ana.summary if ana else "",
                    "excerpt": v.transcript[:3500],
                }
            )

    if len(sources) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please select at least 2 analyzed documents or videos to compare.",
        )

    try:
        comparison = compare_multiple_sources(
            sources=sources,
            question=payload.question,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return comparison
