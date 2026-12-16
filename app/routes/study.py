"""Smart Study Workspace routes: Notes, Flashcards, Quizzes, and Revision Mode."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.document import Document
from app.models.study_material import StudyMaterial
from app.models.user import User
from app.models.video import Video
from app.services.ai_service import AIProviderError, AIRateLimitError, MissingAPIKeyError
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.rate_limit import enforce_ai_rate_limit
from app.services.study_service import (
    generate_flashcards,
    generate_quiz,
    generate_revision_sheet,
    generate_smart_notes,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class GenerateNotesRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document|image)$")
    source_id: int
    style: str = Field(
        default="detailed",
        pattern="^(short|detailed|exam_oriented|bullet_point|topic_wise)$",
    )


class GenerateFlashcardsRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document|image)$")
    source_id: int
    count: int = Field(default=10, ge=4, le=25)


class GenerateQuizRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document|image)$")
    source_id: int
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    count: int = Field(default=8, ge=4, le=20)


class GenerateRevisionRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document|image)$")
    source_id: int


def _resolve_source(db: Session, user_id: int, source_type: str, source_id: int) -> tuple[str, str]:
    if source_type == "video":
        vid = (
            db.query(Video).filter(Video.id == source_id, Video.user_id == user_id).first()
        )
        if not vid or not vid.transcript.strip():
            raise HTTPException(
                status_code=404,
                detail="Analyzed video with transcript not found.",
            )
        return vid.title, vid.transcript

    doc = (
        db.query(Document)
        .filter(Document.id == source_id, Document.user_id == user_id)
        .first()
    )
    if not doc or not doc.extracted_text.strip():
        raise HTTPException(
            status_code=404,
            detail="Processed document or image with extracted text not found.",
        )
    return doc.title, doc.extracted_text


@router.get("/study", response_class=HTMLResponse)
async def study_page(
    request: Request,
    material_id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    documents = (
        db.query(Document)
        .filter(Document.user_id == user.id)
        .order_by(Document.uploaded_at.desc())
        .all()
    )
    videos = (
        db.query(Video)
        .filter(Video.user_id == user.id)
        .order_by(Video.created_at.desc())
        .all()
    )
    materials = (
        db.query(StudyMaterial)
        .filter(StudyMaterial.user_id == user.id)
        .order_by(StudyMaterial.created_at.desc())
        .limit(30)
        .all()
    )
    selected_material = None
    if material_id is not None:
        selected_material = (
            db.query(StudyMaterial)
            .filter(StudyMaterial.id == material_id, StudyMaterial.user_id == user.id)
            .first()
        )

    return templates.TemplateResponse(
        request,
        "study.html",
        {
            "user": user,
            "active_page": "study",
            "documents": documents,
            "videos": videos,
            "materials": materials,
            "selected_material": selected_material,
        },
    )


@router.post("/api/study/generate-notes")
def api_generate_notes(
    request: Request,
    payload: GenerateNotesRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    title, text = _resolve_source(db, user.id, payload.source_type, payload.source_id)
    try:
        data = generate_smart_notes(
            title=title,
            source_text=text,
            style=payload.style,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    mat = StudyMaterial(
        user_id=user.id,
        source_type=payload.source_type,
        source_id=payload.source_id,
        title=f"Notes ({payload.style}): {title}"[:255],
        material_type="notes",
        content=data,
    )
    db.add(mat)
    db.commit()
    db.refresh(mat)
    return {"id": mat.id, "title": mat.title, "material_type": mat.material_type, "content": mat.content}


@router.post("/api/study/generate-flashcards")
def api_generate_flashcards(
    request: Request,
    payload: GenerateFlashcardsRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    title, text = _resolve_source(db, user.id, payload.source_type, payload.source_id)
    try:
        data = generate_flashcards(
            title=title,
            source_text=text,
            count=payload.count,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    mat = StudyMaterial(
        user_id=user.id,
        source_type=payload.source_type,
        source_id=payload.source_id,
        title=f"Flashcards: {title}"[:255],
        material_type="flashcards",
        content=data,
    )
    db.add(mat)
    db.commit()
    db.refresh(mat)
    return {"id": mat.id, "title": mat.title, "material_type": mat.material_type, "content": mat.content}


@router.post("/api/study/generate-quiz")
def api_generate_quiz(
    request: Request,
    payload: GenerateQuizRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    title, text = _resolve_source(db, user.id, payload.source_type, payload.source_id)
    try:
        data = generate_quiz(
            title=title,
            source_text=text,
            difficulty=payload.difficulty,
            count=payload.count,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    mat = StudyMaterial(
        user_id=user.id,
        source_type=payload.source_type,
        source_id=payload.source_id,
        title=f"Quiz ({payload.difficulty}): {title}"[:255],
        material_type="quiz",
        content=data,
    )
    db.add(mat)
    db.commit()
    db.refresh(mat)
    return {"id": mat.id, "title": mat.title, "material_type": mat.material_type, "content": mat.content}


@router.post("/api/study/generate-revision")
def api_generate_revision(
    request: Request,
    payload: GenerateRevisionRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    title, text = _resolve_source(db, user.id, payload.source_type, payload.source_id)
    try:
        data = generate_revision_sheet(
            title=title,
            source_text=text,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    mat = StudyMaterial(
        user_id=user.id,
        source_type=payload.source_type,
        source_id=payload.source_id,
        title=f"Revision Sheet: {title}"[:255],
        material_type="revision",
        content=data,
    )
    db.add(mat)
    db.commit()
    db.refresh(mat)
    return {"id": mat.id, "title": mat.title, "material_type": mat.material_type, "content": mat.content}


@router.get("/api/study/materials")
async def api_list_study_materials(
    material_type: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    q = db.query(StudyMaterial).filter(StudyMaterial.user_id == user.id)
    if material_type:
        q = q.filter(StudyMaterial.material_type == material_type)
    items = q.order_by(StudyMaterial.created_at.desc()).all()
    return {
        "materials": [
            {
                "id": m.id,
                "title": m.title,
                "source_type": m.source_type,
                "source_id": m.source_id,
                "material_type": m.material_type,
                "content": m.content,
                "created_at": m.created_at.isoformat(),
            }
            for m in items
        ]
    }


@router.delete("/api/study/{material_id}")
async def api_delete_study_material(
    material_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    mat = (
        db.query(StudyMaterial)
        .filter(StudyMaterial.id == material_id, StudyMaterial.user_id == user.id)
        .first()
    )
    if not mat:
        raise HTTPException(status_code=404, detail="Study material not found.")
    db.delete(mat)
    db.commit()
    return {"deleted": True}
