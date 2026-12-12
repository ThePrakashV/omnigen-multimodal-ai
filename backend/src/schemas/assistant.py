from datetime import datetime

from pydantic import AwareDatetime, BaseModel, Field, field_validator


class TaskCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    # Must carry a time zone, so the server never guesses one
    due_at: AwareDatetime | None = None

    @field_validator("title")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Title is empty")
        return value


class TaskUpdate(BaseModel):
    done: bool


class TaskRead(BaseModel):
    id: int
    title: str
    due_at: datetime | None
    done: bool
    notified: bool
    created_at: datetime


class CommandRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    # Minutes east of UTC of the browser (India = 330)
    tz_offset_minutes: int = Field(default=0, ge=-720, le=840)


class CommandResponse(BaseModel):
    # False: not a task command, the page sends the text to the normal chat
    handled: bool
    reply: str = ""