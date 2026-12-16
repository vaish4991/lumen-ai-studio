"""YouTube Video Intelligence page and API routes."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.analysis import Analysis
from app.models.user import User
from app.models.video import Video
from app.services.ai_service import AIProviderError, AIRateLimitError, MissingAPIKeyError
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.embedding_service import index_video_chunks
from app.services.rate_limit import enforce_ai_rate_limit
from app.services.transcript_service import (
    TranscriptUnavailableError,
    YouTubeValidationError,
    extract_youtube_video_id,
    fetch_youtube_metadata,
    fetch_youtube_transcript,
    parse_manual_transcript,
)
from app.services.video_service import (
    analyze_video_transcript,
    generate_project_ideas,
    translate_analysis_content,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class VideoURLRequest(BaseModel):
    video_url: str = Field(..., min_length=5, max_length=512)
    manual_transcript: Optional[str] = None
    custom_title: Optional[str] = None


class TranslateRequest(BaseModel):
    language: str = Field(..., pattern="^(English|Hindi|Marathi|english|hindi|marathi)$")


@router.get("/video", response_class=HTMLResponse)
async def video_page(
    request: Request,
    id: Optional[int] = None,
    url: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    videos = (
        db.query(Video)
        .filter(Video.user_id == user.id)
        .order_by(Video.created_at.desc())
        .limit(20)
        .all()
    )
    selected_video = None
    selected_analysis = None
    if id is not None:
        selected_video = (
            db.query(Video).filter(Video.id == id, Video.user_id == user.id).first()
        )
        if selected_video:
            selected_analysis = (
                db.query(Analysis)
                .filter(Analysis.video_id == selected_video.id, Analysis.user_id == user.id)
                .order_by(Analysis.created_at.desc())
                .first()
            )

    return templates.TemplateResponse(
        request,
        "video.html",
        {
            "user": user,
            "active_page": "video",
            "videos": videos,
            "selected_video": selected_video,
            "selected_analysis": selected_analysis,
            "prefill_url": url or "",
        },
    )


@router.post("/api/video/transcript")
def api_fetch_transcript(
    payload: VideoURLRequest,
    user: User = Depends(require_current_user),
):
    try:
        vid = extract_youtube_video_id(payload.video_url)
    except YouTubeValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    meta = fetch_youtube_metadata(vid)
    try:
        if payload.manual_transcript and payload.manual_transcript.strip():
            tr = parse_manual_transcript(payload.manual_transcript)
        else:
            tr = fetch_youtube_transcript(vid)
    except TranscriptUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return {
        "video_id": vid,
        "title": payload.custom_title or meta["title"],
        "channel": meta["channel"],
        "thumbnail_url": meta["thumbnail_url"],
        "duration": meta["duration"] or tr["estimated_duration"],
        "segments": tr["segments"],
        "transcript": tr["full_text"],
    }


@router.post("/api/video/analyze")
def api_analyze_video(
    request: Request,
    payload: VideoURLRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    try:
        vid = extract_youtube_video_id(payload.video_url)
    except YouTubeValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    meta = fetch_youtube_metadata(vid)
    try:
        if payload.manual_transcript and payload.manual_transcript.strip():
            tr = parse_manual_transcript(payload.manual_transcript)
        else:
            tr = fetch_youtube_transcript(vid)
    except TranscriptUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    duration = meta["duration"] or tr["estimated_duration"]
    title = (payload.custom_title or meta["title"] or f"YouTube Video ({vid})")[:255]

    video_row = Video(
        user_id=user.id,
        video_url=meta["canonical_url"],
        video_id=vid,
        title=title,
        channel=meta["channel"][:255],
        thumbnail_url=meta["thumbnail_url"],
        transcript=tr["full_text"],
        transcript_segments_json=tr["segments"],
        duration=duration,
        processing_status="processing",
    )
    db.add(video_row)
    db.commit()
    db.refresh(video_row)

    try:
        index_video_chunks(
            db=db,
            video_id=video_row.id,
            segments=tr["segments"],
            provider_override=user.preferred_provider,
        )
        ai_data = analyze_video_transcript(
            title=video_row.title,
            channel=video_row.channel,
            duration=video_row.duration,
            full_transcript=tr["full_text"],
            official_chapters=meta.get("chapters"),
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        video_row.processing_status = "failed"
        video_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        video_row.processing_status = "failed"
        video_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        video_row.processing_status = "failed"
        video_row.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=502, detail=str(exc))

    key_points = [
        h.get("topic", "")
        for h in ai_data.get("important_highlights", [])
        if isinstance(h, dict) and h.get("topic")
    ]
    analysis_row = Analysis(
        user_id=user.id,
        video_id=video_row.id,
        analysis_type="video",
        summary=ai_data.get("overall_summary", ""),
        key_points=key_points,
        detailed_analysis=ai_data,
        metadata_json={
            "main_topic": ai_data.get("main_topic", ""),
            "estimated_reading_time": ai_data.get("estimated_reading_time", ""),
        },
        knowledge_graph_json=ai_data.get("knowledge_graph", {}),
    )
    video_row.processing_status = "completed"
    db.add(analysis_row)
    db.commit()
    db.refresh(analysis_row)

    return {
        "video": _serialize_video(video_row),
        "analysis": ai_data,
        "analysis_id": analysis_row.id,
    }


@router.get("/api/video/{video_db_id}")
async def api_get_video(
    video_db_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    video_row = (
        db.query(Video)
        .filter(Video.id == video_db_id, Video.user_id == user.id)
        .first()
    )
    if not video_row:
        raise HTTPException(status_code=404, detail="Video not found.")

    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.video_id == video_row.id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    return {
        "video": _serialize_video(video_row),
        "analysis": analysis_row.detailed_analysis if analysis_row else None,
        "translations": analysis_row.translations_json if analysis_row else {},
        "analysis_id": analysis_row.id if analysis_row else None,
    }


@router.post("/api/video/{video_db_id}/translate")
def api_translate_video(
    request: Request,
    video_db_id: int,
    payload: TranslateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.video_id == video_db_id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    if not analysis_row:
        raise HTTPException(status_code=404, detail="Video analysis not found.")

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


@router.post("/api/video/{video_db_id}/projects")
def api_video_projects(
    request: Request,
    video_db_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)
    video_row = (
        db.query(Video).filter(Video.id == video_db_id, Video.user_id == user.id).first()
    )
    analysis_row = (
        db.query(Analysis)
        .filter(Analysis.video_id == video_db_id, Analysis.user_id == user.id)
        .order_by(Analysis.created_at.desc())
        .first()
    )
    if not video_row or not analysis_row:
        raise HTTPException(status_code=404, detail="Video analysis not found.")

    concepts = (
        analysis_row.detailed_analysis.get("additional_intelligence", {}).get(
            "key_concepts", []
        )
        or analysis_row.key_points
        or []
    )
    try:
        projects = generate_project_ideas(
            title=video_row.title,
            summary=analysis_row.summary,
            key_concepts=concepts,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"projects": projects}


def _serialize_video(v: Video) -> dict:
    return {
        "id": v.id,
        "video_url": v.video_url,
        "video_id": v.video_id,
        "title": v.title,
        "channel": v.channel,
        "thumbnail_url": v.thumbnail_url,
        "duration": v.duration,
        "processing_status": v.processing_status,
        "transcript": v.transcript,
        "segments": v.transcript_segments_json,
        "created_at": v.created_at.isoformat(),
    }
