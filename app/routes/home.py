"""Landing page, authentication, and settings routes."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from app.config import BASE_DIR, settings
from app.database.database import get_db
from app.models.user import User
from app.services.ai_service import ai_service
from app.services.auth_service import (
    SESSION_MAX_AGE_SECONDS,
    create_session_token,
    get_current_user_optional,
    hash_password,
    require_current_user,
    verify_password,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class ProviderUpdateRequest(BaseModel):
    preferred_provider: str = Field(..., pattern="^(gemini|openai)$")


@router.get("/", response_class=HTMLResponse)
async def landing_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"user": user, "active_page": "home"},
    )


@router.get("/login", response_class=HTMLResponse)
async def login_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
):
    if user:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request,
        "auth.html",
        {"user": None, "mode": "login", "active_page": "auth"},
    )


@router.get("/register", response_class=HTMLResponse)
async def register_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
):
    if user:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request,
        "auth.html",
        {"user": None, "mode": "register", "active_page": "auth"},
    )


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    provider_status = ai_service.get_provider_status(user.preferred_provider)
    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "user": user,
            "active_page": "settings",
            "provider_status": provider_status,
            "max_upload_mb": settings.MAX_UPLOAD_SIZE_MB,
        },
    )


@router.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
async def api_register(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    email_norm = payload.email.lower().strip()
    existing = db.query(User).filter(User.email == email_norm).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        name=payload.name.strip(),
        email=email_norm,
        hashed_password=hash_password(payload.password),
        preferred_provider=settings.AI_PROVIDER,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_session_token(user.id)
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_MAX_AGE_SECONDS,
    )
    return {
        "user": {"id": user.id, "name": user.name, "email": user.email},
        "message": "Account created successfully.",
    }


@router.post("/api/auth/login")
async def api_login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    email_norm = payload.email.lower().strip()
    user = db.query(User).filter(User.email == email_norm).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_session_token(user.id)
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_MAX_AGE_SECONDS,
    )
    return {
        "user": {"id": user.id, "name": user.name, "email": user.email},
        "message": "Signed in successfully.",
    }


@router.post("/api/auth/logout")
async def api_logout(response: Response):
    response.delete_cookie(key=settings.SESSION_COOKIE_NAME)
    return {"message": "Signed out."}


@router.get("/api/auth/me")
async def api_me(user: User = Depends(require_current_user)):
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "preferred_provider": user.preferred_provider or settings.AI_PROVIDER,
    }


@router.post("/api/settings/provider")
async def update_provider(
    payload: ProviderUpdateRequest,
    user: User = Depends(require_current_user),
    db: Session = Depends(get_db),
):
    user.preferred_provider = payload.preferred_provider
    db.commit()
    return {
        "preferred_provider": user.preferred_provider,
        "status": ai_service.get_provider_status(user.preferred_provider),
    }
