"""Video model for YouTube Video Intelligence."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship

from app.database.database import Base


class Video(Base):
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    video_url = Column(String(512), nullable=False)
    video_id = Column(String(32), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    channel = Column(String(255), default="Unknown Channel", nullable=False)
    thumbnail_url = Column(String(512), nullable=True)
    transcript = Column(Text, default="", nullable=False)
    transcript_segments_json = Column(JSON, default=list, nullable=False)
    duration = Column(Integer, default=0, nullable=False)  # duration in seconds
    processing_status = Column(String(32), default="pending", nullable=False, index=True)
    error_message = Column(Text, nullable=True)
    folder_name = Column(String(120), default="General", nullable=False)
    is_favorite = Column(Boolean, default=False, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    user = relationship("User", back_populates="videos")
    analyses = relationship(
        "Analysis", back_populates="video", cascade="all, delete-orphan"
    )
    chunks = relationship(
        "DocumentChunk", back_populates="video", cascade="all, delete-orphan"
    )
