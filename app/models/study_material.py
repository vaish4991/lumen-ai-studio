"""StudyMaterial model for notes, flashcards, quizzes, and revision sheets."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import relationship

from app.database.database import Base


class StudyMaterial(Base):
    __tablename__ = "study_materials"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_type = Column(String(32), nullable=False)  # video, document, image
    source_id = Column(Integer, nullable=False, index=True)
    title = Column(String(255), nullable=False)
    material_type = Column(
        String(32), nullable=False, index=True
    )  # notes, flashcards, quiz, revision
    content = Column(JSON, default=dict, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    user = relationship("User", back_populates="study_materials")
