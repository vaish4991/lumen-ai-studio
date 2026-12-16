"""Tag and ItemTag models for Knowledge Library organization."""

from sqlalchemy import Column, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import relationship

from app.database.database import Base


class Tag(Base):
    __tablename__ = "tags"
    __table_args__ = (UniqueConstraint("user_id", "name", name="uq_user_tag_name"),)

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name = Column(String(64), nullable=False)

    user = relationship("User", back_populates="tags")
    items = relationship(
        "ItemTag", back_populates="tag", cascade="all, delete-orphan"
    )


class ItemTag(Base):
    __tablename__ = "item_tags"
    __table_args__ = (
        UniqueConstraint("tag_id", "item_type", "item_id", name="uq_tag_item"),
    )

    id = Column(Integer, primary_key=True, index=True)
    tag_id = Column(
        Integer, ForeignKey("tags.id", ondelete="CASCADE"), nullable=False, index=True
    )
    item_type = Column(String(32), nullable=False)  # video, document
    item_id = Column(Integer, nullable=False, index=True)

    tag = relationship("Tag", back_populates="items")
