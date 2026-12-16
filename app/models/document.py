"""Document and DocumentChunk models for PDFs, DOCX, TXT, Images, and RAG."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database.database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title = Column(String(255), nullable=False)
    file_name = Column(String(255), nullable=False)
    file_type = Column(String(32), nullable=False, index=True)  # pdf, docx, txt, image
    file_path = Column(String(512), nullable=False)
    file_size = Column(Integer, default=0, nullable=False)
    page_count = Column(Integer, default=1, nullable=False)
    extracted_text = Column(Text, default="", nullable=False)
    pages_json = Column(JSON, default=list, nullable=False)
    processing_status = Column(String(32), default="pending", nullable=False, index=True)
    error_message = Column(Text, nullable=True)
    folder_name = Column(String(120), default="General", nullable=False)
    is_favorite = Column(Boolean, default=False, nullable=False)
    uploaded_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    user = relationship("User", back_populates="documents")
    analyses = relationship(
        "Analysis", back_populates="document", cascade="all, delete-orphan"
    )
    chunks = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, index=True
    )
    video_id = Column(
        Integer, ForeignKey("videos.id", ondelete="CASCADE"), nullable=True, index=True
    )
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=True)
    timestamp_start = Column(Integer, nullable=True)  # seconds for videos
    content = Column(Text, nullable=False)
    embedding_json = Column(JSON, nullable=True)

    document = relationship("Document", back_populates="chunks")
    video = relationship("Video", back_populates="chunks")
