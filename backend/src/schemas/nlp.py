from pydantic import BaseModel, Field, field_validator

MAX_TEXT_CHARS = 20000


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be empty")
        return value


class EntityRead(BaseModel):
    text: str
    label: str
    start: int
    end: int


class AnalyzeResponse(BaseModel):
    char_count: int
    token_count: int
    sentence_count: int
    sentences: list[str]
    entities: list[EntityRead]
    entity_counts: dict[str, int]
    elapsed_ms: int


class NlpStatus(BaseModel):
    model: str
    installed: bool
    loaded: bool