"""Expose all ORM models for SQLAlchemy metadata discovery."""

from app.models.user import User
from app.models.document import Document, DocumentChunk
from app.models.video import Video
from app.models.analysis import Analysis
from app.models.conversation import Conversation, Message
from app.models.study_material import StudyMaterial
from app.models.tag import Tag, ItemTag
from app.models.task_job import TaskJob

__all__ = [
    "User",
    "Document",
    "DocumentChunk",
    "Video",
    "Analysis",
    "Conversation",
    "Message",
    "StudyMaterial",
    "Tag",
    "ItemTag",
    "TaskJob",
]
