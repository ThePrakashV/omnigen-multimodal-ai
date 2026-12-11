"""Phase 19 live check: real Silero VAD + the app's real Whisper engine.

Feeds data\\wake\\*.wav (made with Piper) to a VoiceSession in 100 ms pieces,
like a microphone would. No server needed. Run from omnigen\\backend:
    python -m src.voice.live_check
"""

import sys
import time
from pathlib import Path

import librosa
import numpy as np

from src.api.routes.voice_ws import LANGUAGE, WAKE_PROMPT
from src.speech.transcriber import get_transcriber
from src.voice.audio import SAMPLE_RATE, pcm16_to_wav
from src.voice.session import PURPOSE_WAKE, VoiceSession
from src.voice.vad import SileroVadScorer

DATA_DIR = Path("data/wake")
CHUNK_BYTES = SAMPLE_RATE // 10 * 2  # 100 ms of 16-bit audio
SHOWN = ("wake", "armed", "command", "no_wake", "command_empty", "armed_timeout")


def silence(seconds: float) -> bytes:
    return bytes(int(seconds * SAMPLE_RATE) * 2)


def load_clip(name: str) -> bytes:
    audio, _ = librosa.load(str(DATA_DIR / name), sr=SAMPLE_RATE, mono=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    return silence(0.3) + pcm + silence(1.0)  # the silence ends the sentence


def pump(session: VoiceSession, transcriber, pcm: bytes, log: list[str]) -> list[dict]:
    """Feed audio like a microphone; transcribe each sentence with the real engine."""
    events: list[dict] = []
    for start in range(0, len(pcm), CHUNK_BYTES):
        result = session.feed(pcm[start:start + CHUNK_BYTES])
        while True:
            events += result.events
            if result.request is None:
                break
            purpose = result.request.purpose
            prompt = WAKE_PROMPT if purpose == PURPOSE_WAKE else None
            began = time.perf_counter()
            transcription = transcriber.transcribe(
                pcm16_to_wav(result.request.pcm), LANGUAGE, prompt
            )
            text = " ".join(segment.text for segment in transcription.segments).strip()
            log.append(
                f"      heard ({purpose}): {text!r} "
                f"in {(time.perf_counter() - began) * 1000:.0f} ms"
            )
            events += session.on_transcript(purpose, text)
            result = session.feed(b"")
    return [event for event in events if event["type"] in SHOWN]


def kinds(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


def main() -> int:
    transcriber = get_transcriber()
    status = transcriber.describe()
    print("whisper:", status)
    if not status.get("model_exists"):
        print("RESULT: FAIL (models/whisper-base not found, run from omnigen\\backend)")
        return 1

    vad = SileroVadScorer()  # one model for every scenario
    results: list[tuple[str, bool]] = []

    def check(label: str, ok: bool, events: list[dict], log: list[str]) -> None:
        results.append((label, ok))
        print(f"[{'OK' if ok else 'WRONG'}] {label}: {kinds(events)}")
        for line in log:
            print(line)

    # 1. wake alone, then a command in the next sentence
    log: list[str] = []
    session = VoiceSession(vad)
    first = pump(session, transcriber, load_clip("wake_1.wav"), log)
    second = pump(session, transcriber, load_clip("other_1.wav"), log)
    command = next((e["text"] for e in second if e["type"] == "command"), "")
    check(
        "wake alone, then command",
        kinds(first) == ["wake", "armed"]
        and kinds(second) == ["command"]
        and "hello" in command.lower(),
        first + second,
        log,
    )

    # 2. wake and command in one sentence
    log = []
    session = VoiceSession(vad)
    events = pump(session, transcriber, load_clip("wake_2.wav"), log)
    command = next((e["text"] for e in events if e["type"] == "command"), "")
    check(
        "wake + command in one sentence",
        kinds(events) == ["wake", "command"] and "time" in command.lower(),
        events,
        log,
    )

    # 3. other speech must not wake it
    for name in ("other_1.wav", "other_2.wav", "other_3.wav"):
        log = []
        session = VoiceSession(vad)
        events = pump(session, transcriber, load_clip(name), log)
        check(f"{name} is ignored", kinds(events) == ["no_wake"], events, log)

    # 4. silence gives nothing
    log = []
    session = VoiceSession(vad)
    events = pump(session, transcriber, silence(3.0), log)
    check("3 seconds of silence", events == [], events, log)

    good = sum(1 for _, ok in results if ok)
    print(f"{good}/{len(results)} correct")
    print("RESULT: PASS" if good == len(results) else "RESULT: FAIL")
    return 0 if good == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())