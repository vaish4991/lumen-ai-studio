"""Knowledge Library and One-Click Export routes."""

from pathlib import Path
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.analysis import Analysis
from app.models.document import Document
from app.models.study_material import StudyMaterial
from app.models.tag import ItemTag, Tag
from app.models.user import User
from app.models.video import Video
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.export_service import (
    export_flashcards_csv,
    export_text_docx,
    export_to_pdf,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class LibrarySaveRequest(BaseModel):
    item_type: str = Field(..., pattern="^(video|document)$")
    item_id: int
    title: Optional[str] = Field(None, min_length=1, max_length=255)
    folder_name: Optional[str] = Field(None, min_length=1, max_length=120)
    is_favorite: Optional[bool] = None
    tags: Optional[list[str]] = None


class ExportPDFRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document|study)$")
    source_id: int


class ExportCSVRequest(BaseModel):
    study_material_id: int


class ExportTextRequest(BaseModel):
    source_type: str = Field(..., pattern="^(video|document)$")
    source_id: int
    format: str = Field(default="txt", pattern="^(txt|docx)$")


def _get_item_tags(db: Session, user_id: int, item_type: str, item_id: int) -> list[str]:
    rows = (
        db.query(Tag.name)
        .join(ItemTag, ItemTag.tag_id == Tag.id)
        .filter(
            Tag.user_id == user_id,
            ItemTag.item_type == item_type,
            ItemTag.item_id == item_id,
        )
        .all()
    )
    return [r[0] for r in rows]


def _build_library_items(
    db: Session,
    user_id: int,
    search: str = "",
    content_type: str = "all",
    sort: str = "newest",
    favorite_only: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    q_lower = (search or "").strip().lower()

    if content_type in ("all", "video"):
        vids = db.query(Video).filter(Video.user_id == user_id).all()
        for v in vids:
            if favorite_only and not v.is_favorite:
                continue
            if q_lower and q_lower not in v.title.lower() and q_lower not in v.channel.lower():
                continue
            items.append(
                {
                    "id": v.id,
                    "item_type": "video",
                    "display_type": "Video",
                    "title": v.title,
                    "subtitle": v.channel,
                    "folder": v.folder_name,
                    "is_favorite": v.is_favorite,
                    "status": v.processing_status,
                    "tags": _get_item_tags(db, user_id, "video", v.id),
                    "created_at": v.created_at.isoformat(),
                    "detail_url": f"/library/video/{v.id}",
                    "open_url": f"/video?id={v.id}",
                }
            )

    if content_type in ("all", "research", "image", "document"):
        docs = db.query(Document).filter(Document.user_id == user_id).all()
        for d in docs:
            is_img = d.file_type == "image"
            if content_type == "image" and not is_img:
                continue
            if content_type == "research" and is_img:
                continue
            if favorite_only and not d.is_favorite:
                continue
            if q_lower and q_lower not in d.title.lower() and q_lower not in d.file_name.lower():
                continue
            items.append(
                {
                    "id": d.id,
                    "item_type": "document",
                    "display_type": "Image" if is_img else d.file_type.upper(),
                    "title": d.title,
                    "subtitle": f"{d.file_name} • {d.page_count} page(s)",
                    "folder": d.folder_name,
                    "is_favorite": d.is_favorite,
                    "status": d.processing_status,
                    "tags": _get_item_tags(db, user_id, "document", d.id),
                    "created_at": d.uploaded_at.isoformat(),
                    "detail_url": f"/library/document/{d.id}",
                    "open_url": f"/{'image' if is_img else 'research'}?id={d.id}",
                }
            )

    if content_type in ("all", "notes", "flashcards", "quiz", "study"):
        mats = db.query(StudyMaterial).filter(StudyMaterial.user_id == user_id).all()
        for m in mats:
            if content_type in ("notes", "flashcards", "quiz") and m.material_type != content_type:
                continue
            if favorite_only:
                continue
            if q_lower and q_lower not in m.title.lower():
                continue
            items.append(
                {
                    "id": m.id,
                    "item_type": "study",
                    "display_type": m.material_type.title(),
                    "title": m.title,
                    "subtitle": f"Generated from {m.source_type}",
                    "folder": "Study Workspace",
                    "is_favorite": False,
                    "status": "completed",
                    "tags": [],
                    "created_at": m.created_at.isoformat(),
                    "detail_url": f"/study?material_id={m.id}",
                    "open_url": f"/study?material_id={m.id}",
                }
            )

    reverse = sort != "oldest"
    items.sort(key=lambda x: x["created_at"], reverse=reverse)
    return items


@router.get("/library", response_class=HTMLResponse)
async def library_page(
    request: Request,
    q: str = "",
    type: str = "all",
    sort: str = "newest",
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    items = _build_library_items(db, user.id, search=q, content_type=type, sort=sort)
    return templates.TemplateResponse(
        request,
        "library.html",
        {
            "user": user,
            "active_page": "library",
            "items": items,
            "search": q,
            "filter_type": type,
            "sort": sort,
        },
    )


@router.get("/library/{item_type}/{item_id}", response_class=HTMLResponse)
async def library_detail_page(
    request: Request,
    item_type: str,
    item_id: int,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    item = None
    analysis = None
    study_materials = []

    if item_type == "video":
        item = db.query(Video).filter(Video.id == item_id, Video.user_id == user.id).first()
        if item:
            analysis = (
                db.query(Analysis)
                .filter(Analysis.video_id == item.id, Analysis.user_id == user.id)
                .order_by(Analysis.created_at.desc())
                .first()
            )
            study_materials = (
                db.query(StudyMaterial)
                .filter(
                    StudyMaterial.user_id == user.id,
                    StudyMaterial.source_type == "video",
                    StudyMaterial.source_id == item.id,
                )
                .all()
            )
    elif item_type == "document":
        item = db.query(Document).filter(Document.id == item_id, Document.user_id == user.id).first()
        if item:
            analysis = (
                db.query(Analysis)
                .filter(Analysis.document_id == item.id, Analysis.user_id == user.id)
                .order_by(Analysis.created_at.desc())
                .first()
            )
            study_materials = (
                db.query(StudyMaterial)
                .filter(
                    StudyMaterial.user_id == user.id,
                    StudyMaterial.source_type.in_(["document", "image"]),
                    StudyMaterial.source_id == item.id,
                )
                .all()
            )

    if not item:
        raise HTTPException(status_code=404, detail="Library item not found.")

    tags = _get_item_tags(db, user.id, item_type, item_id)
    return templates.TemplateResponse(
        request,
        "library_detail.html",
        {
            "user": user,
            "active_page": "library",
            "item_type": item_type,
            "item": item,
            "analysis": analysis,
            "study_materials": study_materials,
            "tags": tags,
        },
    )


@router.get("/api/library")
async def api_list_library(
    q: str = "",
    type: str = "all",
    sort: str = "newest",
    favorite: bool = False,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    items = _build_library_items(
        db,
        user.id,
        search=q,
        content_type=type,
        sort=sort,
        favorite_only=favorite,
    )
    return {"items": items, "total": len(items)}


@router.post("/api/library/save")
async def api_save_library_metadata(
    payload: LibrarySaveRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    model_cls = Video if payload.item_type == "video" else Document
    row = (
        db.query(model_cls)
        .filter(model_cls.id == payload.item_id, model_cls.user_id == user.id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Item not found.")

    if payload.title is not None:
        row.title = payload.title.strip()
    if payload.folder_name is not None:
        row.folder_name = payload.folder_name.strip()
    if payload.is_favorite is not None:
        row.is_favorite = payload.is_favorite

    if payload.tags is not None:
        db.query(ItemTag).filter(
            ItemTag.item_type == payload.item_type,
            ItemTag.item_id == payload.item_id,
        ).delete()
        for raw_tag in payload.tags:
            tname = raw_tag.strip()
            if not tname:
                continue
            tag = (
                db.query(Tag)
                .filter(Tag.user_id == user.id, Tag.name == tname)
                .first()
            )
            if not tag:
                tag = Tag(user_id=user.id, name=tname)
                db.add(tag)
                db.flush()
            db.add(
                ItemTag(
                    tag_id=tag.id,
                    item_type=payload.item_type,
                    item_id=payload.item_id,
                )
            )

    db.commit()
    return {"saved": True, "id": row.id, "title": row.title, "is_favorite": row.is_favorite}


@router.delete("/api/library/{item_id}")
async def api_delete_library_item(
    item_id: int,
    item_type: str = "document",
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    if item_type == "video":
        row = db.query(Video).filter(Video.id == item_id, Video.user_id == user.id).first()
    elif item_type == "study":
        row = (
            db.query(StudyMaterial)
            .filter(StudyMaterial.id == item_id, StudyMaterial.user_id == user.id)
            .first()
        )
    else:
        row = db.query(Document).filter(Document.id == item_id, Document.user_id == user.id).first()
        if row and row.file_path:
            Path(row.file_path).unlink(missing_ok=True)

    if not row:
        raise HTTPException(status_code=404, detail="Item not found.")

    db.delete(row)
    db.commit()
    return {"deleted": True}


@router.post("/api/export/pdf")
async def api_export_pdf(
    payload: ExportPDFRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    sections: list[tuple[str, str]] = []
    title = "LUMEN Export"
    subtitle = "Knowledge Report"

    if payload.source_type == "video":
        vid = db.query(Video).filter(Video.id == payload.source_id, Video.user_id == user.id).first()
        ana = (
            db.query(Analysis)
            .filter(Analysis.video_id == payload.source_id, Analysis.user_id == user.id)
            .order_by(Analysis.created_at.desc())
            .first()
        )
        if not vid:
            raise HTTPException(status_code=404, detail="Video not found.")
        title = vid.title
        subtitle = f"YouTube Video Intelligence | {vid.channel}"
        if ana:
            sections.append(("Overall Summary", ana.summary))
            smart = (ana.detailed_analysis or {}).get("smart_summary", {})
            if smart.get("detailed_summary"):
                sections.append(("Detailed Summary", smart["detailed_summary"]))
            highlights = (ana.detailed_analysis or {}).get("important_highlights", [])
            if highlights:
                hl_text = "\n".join(
                    f"- [{h.get('timestamp', '00:00')}] {h.get('topic', '')}: {h.get('explanation', '')}"
                    for h in highlights
                )
                sections.append(("Important Highlights", hl_text))
    elif payload.source_type == "document":
        doc = db.query(Document).filter(Document.id == payload.source_id, Document.user_id == user.id).first()
        ana = (
            db.query(Analysis)
            .filter(Analysis.document_id == payload.source_id, Analysis.user_id == user.id)
            .order_by(Analysis.created_at.desc())
            .first()
        )
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        title = doc.title
        subtitle = f"Research Analysis | {doc.file_type.upper()}"
        if ana and isinstance(ana.detailed_analysis, dict):
            sec_dict = ana.detailed_analysis.get("sections", {})
            if sec_dict:
                for k, v in sec_dict.items():
                    sections.append((k.replace("_", " ").title(), str(v)))
            else:
                sections.append(("Summary", ana.summary))
    elif payload.source_type == "study":
        mat = (
            db.query(StudyMaterial)
            .filter(StudyMaterial.id == payload.source_id, StudyMaterial.user_id == user.id)
            .first()
        )
        if not mat:
            raise HTTPException(status_code=404, detail="Study material not found.")
        title = mat.title
        subtitle = f"Smart Study Workspace | {mat.material_type.title()}"
        content = mat.content or {}
        if mat.material_type == "notes":
            sections.append(("Study Notes", content.get("markdown", str(content))))
        elif mat.material_type == "quiz":
            qs = content.get("questions", [])
            q_text = "\n\n".join(
                f"Q{i+1}. {q.get('question', '')}\nAnswer: {q.get('correct_answer', '')}\nExplanation: {q.get('explanation', '')}"
                for i, q in enumerate(qs)
            )
            sections.append(("Quiz Questions & Key", q_text))
        else:
            sections.append(("Study Content", str(content)))

    pdf_bytes = export_to_pdf(title=title, subtitle=subtitle, sections=sections)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="lumen_{payload.source_type}_{payload.source_id}.pdf"'},
    )


@router.post("/api/export/csv")
async def api_export_csv(
    payload: ExportCSVRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    mat = (
        db.query(StudyMaterial)
        .filter(
            StudyMaterial.id == payload.study_material_id,
            StudyMaterial.user_id == user.id,
            StudyMaterial.material_type == "flashcards",
        )
        .first()
    )
    if not mat:
        raise HTTPException(status_code=404, detail="Flashcards set not found.")
    cards = (mat.content or {}).get("cards", [])
    csv_bytes = export_flashcards_csv(cards)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="lumen_flashcards_{mat.id}.csv"'},
    )


@router.post("/api/export/text")
async def api_export_text(
    payload: ExportTextRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    if payload.source_type == "video":
        row = db.query(Video).filter(Video.id == payload.source_id, Video.user_id == user.id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found.")
        title, text = row.title, row.transcript
    else:
        row = db.query(Document).filter(Document.id == payload.source_id, Document.user_id == user.id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found.")
        title, text = row.title, row.extracted_text

    if payload.format == "docx":
        docx_bytes = export_text_docx(title, text)
        return Response(
            content=docx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="lumen_{payload.source_type}_{payload.source_id}.docx"'},
        )

    return Response(
        content=(text or "").encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="lumen_{payload.source_type}_{payload.source_id}.txt"'},
    )
