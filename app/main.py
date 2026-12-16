"""FastAPI application entry point for LUMEN — AI Knowledge Intelligence Studio."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, settings
from app.database.database import init_db
from app.routes import chat, dashboard, home, image, library, research, study, video


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.upload_path
    settings.export_path
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "app" / "static")),
    name="static",
)

app.include_router(home.router)
app.include_router(dashboard.router)
app.include_router(video.router)
app.include_router(research.router)
app.include_router(image.router)
app.include_router(chat.router)
app.include_router(study.router)
app.include_router(library.router)


@app.get("/health")
async def health_check():
    return {"status": "ok", "app": settings.APP_NAME}
