"""TaskJob model for tracking background analysis jobs."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text

from app.database.database import Base


class TaskJob(Base):
    __tablename__ = "task_jobs"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_type = Column(String(64), nullable=False)
    status = Column(
        String(32), default="queued", nullable=False
    )  # queued, processing, completed, failed
    progress = Column(Integer, default=0, nullable=False)
    message = Column(String(255), default="Queued", nullable=False)
    result_json = Column(JSON, default=dict, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
