"""LUMEN AI Assistant (RAG conversational workspace) routes."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.database.database import get_db
from app.models.conversation import Conversation, Message
from app.models.document import Document
from app.models.user import User
from app.models.video import Video
from app.services.ai_service import AIProviderError, AIRateLimitError, MissingAPIKeyError
from app.services.auth_service import get_current_user_optional, require_current_user
from app.services.rag_service import answer_with_rag
from app.services.rate_limit import enforce_ai_rate_limit

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[int] = None
    content_type: str = Field(
        default="general", pattern="^(general|video|research|image|multi)$"
    )
    content_id: Optional[int] = None
    document_ids: list[int] = Field(default_factory=list)
    video_ids: list[int] = Field(default_factory=list)


@router.get("/assistant", response_class=HTMLResponse)
async def assistant_page(
    request: Request,
    conversation_id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    conversations = (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(30)
        .all()
    )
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

    active_conv = None
    if conversation_id is not None:
        active_conv = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
            .first()
        )

    return templates.TemplateResponse(
        request,
        "assistant.html",
        {
            "user": user,
            "active_page": "assistant",
            "conversations": conversations,
            "documents": documents,
            "videos": videos,
            "active_conv": active_conv,
        },
    )


@router.post("/api/chat/message")
def api_chat_message(
    request: Request,
    payload: ChatMessageRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    enforce_ai_rate_limit(request, user.id)

    doc_ids = list(payload.document_ids)
    vid_ids = list(payload.video_ids)
    if payload.content_type in ("research", "image") and payload.content_id:
        if payload.content_id not in doc_ids:
            doc_ids.append(payload.content_id)
    elif payload.content_type == "video" and payload.content_id:
        if payload.content_id not in vid_ids:
            vid_ids.append(payload.content_id)

    conv: Optional[Conversation] = None
    if payload.conversation_id:
        conv = (
            db.query(Conversation)
            .filter(
                Conversation.id == payload.conversation_id,
                Conversation.user_id == user.id,
            )
            .first()
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        conv = Conversation(
            user_id=user.id,
            title=payload.message[:80],
            content_type=payload.content_type,
            content_id=payload.content_id,
            context_ids_json={"document_ids": doc_ids, "video_ids": vid_ids},
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)

    history = [
        {"role": m.role, "content": m.content}
        for m in (
            db.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc())
            .all()
        )
    ]

    try:
        rag_result = answer_with_rag(
            db=db,
            question=payload.message,
            user_id=user.id,
            document_ids=doc_ids or None,
            video_ids=vid_ids or None,
            history=history,
            provider_override=user.preferred_provider,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=payload.message,
        source_references=[],
    )
    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=rag_result["answer"],
        source_references=rag_result["source_references"],
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return {
        "conversation_id": conv.id,
        "title": conv.title,
        "message": {
            "id": assistant_msg.id,
            "role": "assistant",
            "content": assistant_msg.content,
            "source_references": assistant_msg.source_references,
            "created_at": assistant_msg.created_at.isoformat(),
        },
    }


@router.get("/api/chat/history")
async def api_chat_history(
    conversation_id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    if conversation_id is not None:
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
            .first()
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        msgs = (
            db.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc())
            .all()
        )
        return {
            "conversation": {
                "id": conv.id,
                "title": conv.title,
                "content_type": conv.content_type,
                "context_ids": conv.context_ids_json,
            },
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "source_references": m.source_references,
                    "created_at": m.created_at.isoformat(),
                }
                for m in msgs
            ],
        }

    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(30)
        .all()
    )
    return {
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "content_type": c.content_type,
                "created_at": c.created_at.isoformat(),
            }
            for c in convs
        ]
    }


@router.delete("/api/chat/{conversation_id}")
async def api_delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_current_user),
):
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id, Conversation.user_id == user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete(conv)
    db.commit()
    return {"deleted": True}
