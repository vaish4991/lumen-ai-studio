"""Dashboard page, real database statistics, and background task status routes."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.analysis import Analysis
from app.models.document import Document
from app.models.study_material import StudyMaterial
from app.models.task_job import TaskJob
from app.models.user import User
from app.models.video import Video
from app.services.ai_service import ai_service
from app.services.auth_service import get_current_user_optional, require_current_user

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


def _compute_dashboard_stats(db: Session, user_id: int) -> dict:
    total_docs = (
        db.query(func.count(Document.id))
        .filter(Document.user_id == user_id, Document.file_type != "image")
        .scalar()
        or 0
    )
    total_images = (
        db.query(func.count(Document.id))
        .filter(Document.user_id == user_id, Document.file_type == "image")
        .scalar()
        or 0
    )
    total_videos = (
        db.query(func.count(Video.id)).filter(Video.user_id == user_id).scalar() or 0
    )
    total_study = (
        db.query(func.count(StudyMaterial.id))
        .filter(StudyMaterial.user_id == user_id)
        .scalar()
        or 0
    )
    total_analyses = (
        db.query(func.count(Analysis.id))
        .filter(Analysis.user_id == user_id)
        .scalar()
        or 0
    )

    recent_docs = (
        db.query(Document)
        .filter(Document.user_id == user_id)
        .order_by(Document.uploaded_at.desc())
        .limit(5)
        .all()
    )
    recent_videos = (
        db.query(Video)
        .filter(Video.user_id == user_id)
        .order_by(Video.created_at.desc())
        .limit(5)
        .all()
    )
    recent_study = (
        db.query(StudyMaterial)
        .filter(StudyMaterial.user_id == user_id)
        .order_by(StudyMaterial.created_at.desc())
        .limit(5)
        .all()
    )

    recent_items = []
    for v in recent_videos:
        recent_items.append(
            {
                "id": v.id,
                "type": "video",
                "title": v.title,
                "subtitle": v.channel,
                "status": v.processing_status,
                "created_at": v.created_at.isoformat(),
                "url": f"/video?id={v.id}",
            }
        )
    for d in recent_docs:
        kind = "image" if d.file_type == "image" else "research"
        recent_items.append(
            {
                "id": d.id,
                "type": kind,
                "title": d.title,
                "subtitle": f"{d.file_type.upper()} • {d.page_count} page(s)",
                "status": d.processing_status,
                "created_at": d.uploaded_at.isoformat(),
                "url": f"/{kind}?id={d.id}",
            }
        )
    recent_items.sort(key=lambda x: x["created_at"], reverse=True)

    return {
        "total_documents": total_docs,
        "total_images": total_images,
        "total_videos": total_videos,
        "study_materials_generated": total_study,
        "total_analyses": total_analyses,
        "recent_items": recent_items[:8],
        "recent_study": [
            {
                "id": s.id,
                "title": s.title,
                "material_type": s.material_type,
                "created_at": s.created_at.isoformat(),
            }
            for s in recent_study
        ],
        "breakdown": {
            "labels": ["Videos", "Research Docs", "Images", "Study Materials"],
            "counts": [total_videos, total_docs, total_images, total_study],
        },
    }


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    stats = _compute_dashboard_stats(db, user.id)
    provider_status = ai_service.get_provider_status(user.preferred_provider)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "active_page": "dashboard",
            "stats": stats,
            "provider_status": provider_status,
        },
    )


@router.get("/api/dashboard/stats")
async def api_dashboard_stats(
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    return _compute_dashboard_stats(db, user.id)


@router.get("/api/tasks/{task_id}")
async def api_task_status(
    task_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    job = (
        db.query(TaskJob)
        .filter(TaskJob.id == task_id, TaskJob.user_id == user.id)
        .first()
    )
    if not job:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {
        "id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "result": job.result_json,
        "error": job.error_message,
    }
