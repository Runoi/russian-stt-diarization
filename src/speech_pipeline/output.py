"""Сохранение результата: JSON, текст и субтитры SRT."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from speech_pipeline.alignment import UNKNOWN_SPEAKER
from speech_pipeline.domain import Transcript


def speaker_name(speaker: int) -> str:
    """Имя спикера для людей (номера с 0, имена с 1)."""
    return "Unknown" if speaker == UNKNOWN_SPEAKER else f"Speaker {speaker + 1}"


def _clock(seconds: float, separator: str = ".") -> str:
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def to_json(transcript: Transcript) -> str:
    """Сохраняет результат в JSON с отступами."""
    payload = {
        "duration": round(transcript.duration, 3),
        "num_chunks": transcript.num_chunks,
        "speakers": [speaker_name(s) for s in transcript.speakers],
        "utterances": [
            {**asdict(u), "start": round(u.start, 3), "end": round(u.end, 3),
             "speaker": speaker_name(u.speaker)}
            for u in transcript.utterances
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def to_text(transcript: Transcript) -> str:
    """Строка на реплику: ``[hh:mm:ss] Speaker N: text``."""
    return "\n".join(
        f"[{_clock(u.start)[:8]}] {speaker_name(u.speaker)}: {u.text}"
        for u in transcript.utterances
    ) + "\n"


def to_srt(transcript: Transcript) -> str:
    """Субтитры SRT, перед каждым титром имя спикера."""
    blocks = [
        f"{i}\n{_clock(u.start, ',')} --> {_clock(u.end, ',')}\n"
        f"{speaker_name(u.speaker)}: {u.text}\n"
        for i, u in enumerate(transcript.utterances, start=1)
    ]
    return "\n".join(blocks)


WRITERS: dict[str, Callable[[Transcript], str]] = {
    "json": to_json,
    "txt": to_text,
    "srt": to_srt,
}


def write_outputs(
    transcript: Transcript,
    out_dir: Path,
    stem: str,
    formats: list[str],
) -> list[Path]:
    """Записывает результат в нужных форматах.

    Args:
        transcript: результат конвейера.
        out_dir: папка для файлов (создаётся, если её нет).
        stem: имя файла без расширения.
        formats: любые из ``json``, ``txt``, ``srt``.

    Returns:
        Пути записанных файлов.

    Raises:
        ValueError: если формат неизвестен.
    """
    unknown = set(formats) - WRITERS.keys()
    if unknown:
        raise ValueError(f"unknown output format(s): {', '.join(sorted(unknown))}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        path.write_text(WRITERS[fmt](transcript), encoding="utf-8")
        paths.append(path)
    return paths
