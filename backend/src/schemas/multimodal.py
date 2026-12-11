from pydantic import BaseModel


class BoxRead(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class SceneObjectRead(BaseModel):
    index: int
    name: str
    label: str
    confidence: float
    box: BoxRead
    region: str
    size: str


class RelationRead(BaseModel):
    subject: int
    predicate: str
    object: int
    text: str


class SceneRead(BaseModel):
    width: int
    height: int
    object_count: int
    objects: list[SceneObjectRead]
    counts: dict[str, int]
    relations: list[RelationRead]
    summary: str
    dropped: int
    limitations: list[str]


class ImageAnalyzeResponse(BaseModel):
    filename: str
    conf_threshold: float
    scene: SceneRead
    elapsed_ms: int


class AnswerRead(BaseModel):
    kind: str
    answer: str
    value: bool | int | None = None
    evidence: list[str]
    basis: str
    limitations: list[str]


class ImageAskResponse(BaseModel):
    filename: str
    question: str
    conf_threshold: float
    answer: AnswerRead
    summary: str
    object_count: int
    elapsed_ms: int


class MultimodalStatus(BaseModel):
    vision: dict
    features: dict[str, bool]
    limits: dict[str, int]
    notes: list[str]


# ------------------------------------------------------------------ video (22B-2)
class VideoInfoRead(BaseModel):
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


class SamplingRead(BaseModel):
    requested_every_seconds: float
    effective_every_seconds: float
    frames_planned: int
    frames_analyzed: int
    max_frame_side: int


class FrameRead(BaseModel):
    index: int
    time_seconds: float
    object_count: int
    counts: dict[str, int]
    detect_ms: float


class LabelSummaryRead(BaseModel):
    label: str
    frames_present: int
    share_of_frames: float
    first_seen_seconds: float
    last_seen_seconds: float
    max_count: int


class EventRead(BaseModel):
    time_seconds: float
    label: str
    event: str


class PeakFrameRead(BaseModel):
    index: int
    time_seconds: float
    object_count: int
    scene: SceneRead


class TimingRead(BaseModel):
    decode_ms_total: float
    detect_ms_total: float
    detect_ms_avg: float
    detect_ms_max: float
    total_ms: float
    seconds_per_video_second: float


class VideoAnalyzeResponse(BaseModel):
    filename: str
    conf_threshold: float
    video: VideoInfoRead
    sampling: SamplingRead
    frames: list[FrameRead]
    labels: list[LabelSummaryRead]
    events: list[EventRead]
    events_truncated: bool
    peak_frame: PeakFrameRead | None = None
    timing: TimingRead
    truncated: bool
    truncated_reason: str | None = None
    limitations: list[str]


# ------------------------------------------------------------ audio + image (22B-3)
class MentionRead(BaseModel):
    label: str
    negated: bool


class ComparisonRead(BaseModel):
    confirmed: list[str]
    mentioned_not_detected: list[str]
    detected_not_mentioned: list[str]
    absence_consistent: list[str]
    absence_contradicted: list[str]
    summary: str


class AudioTimingRead(BaseModel):
    transcribe_ms: int
    detect_ms: int


class AudioImageAskResponse(BaseModel):
    image_filename: str
    audio_filename: str
    language: str
    language_probability: float
    audio_seconds: float
    transcript: str
    question: str
    conf_threshold: float
    answer: AnswerRead
    summary: str
    object_count: int
    timing: AudioTimingRead
    notes: list[str]


class AudioImageCheckResponse(BaseModel):
    image_filename: str
    audio_filename: str
    language: str
    language_probability: float
    audio_seconds: float
    transcript: str
    conf_threshold: float
    mentions: list[MentionRead]
    comparison: ComparisonRead
    scene: SceneRead
    timing: AudioTimingRead
    notes: list[str]
    limitations: list[str]