from pydantic import BaseModel


class SlugResponse(BaseModel):
    slug: str


class ReadingTimeResponse(BaseModel):
    words: int
    minutes: int