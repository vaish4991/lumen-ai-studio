"""Analysis model storing structured AI intelligence outputs."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship

from app.database.database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, index=True
    )
    video_id = Column(
        Integer, ForeignKey("videos.id", ondelete="CASCADE"), nullable=True, index=True
    )
    analysis_type = Column(
        String(32), nullable=False, index=True
    )  # video, research, image, document
    summary = Column(Text, default="", nullable=False)
    key_points = Column(JSON, default=list, nullable=False)
    detailed_analysis = Column(JSON, default=dict, nullable=False)
    metadata_json = Column("metadata", JSON, default=dict, nullable=False)
    translations_json = Column(JSON, default=dict, nullable=False)
    knowledge_graph_json = Column(JSON, default=dict, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    user = relationship("User", back_populates="analyses")
    document = relationship("Document", back_populates="analyses")
    video = relationship("Video", back_populates="analyses")
