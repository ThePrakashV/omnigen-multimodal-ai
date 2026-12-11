from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.chat import ChatMessage


class ConversationRead(BaseModel):
    conversation_id: str
    messages: list[ChatMessage]


class MemoryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=1000)
    kind: Literal["fact", "episode"] = "fact"


class MemoryRead(BaseModel):
    id: int
    kind: str
    content: str
    created_at: datetime


class MemoryHit(BaseModel):
    id: int
    kind: str
    content: str
    score: float