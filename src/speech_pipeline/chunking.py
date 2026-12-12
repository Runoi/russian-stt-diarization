"""Нарезка длинных записей на чанки с нахлёстом по паузам в речи.

Кластеризация в диаризации плохо масштабируется по длине записи, поэтому длинный
файл диаризуется по частям. Разрез ставится в середину самой длинной паузы незадолго
до номинальной границы чанка, поэтому слова не рвутся. Соседние чанки делят
``overlap_seconds`` звука вокруг разреза, чтобы у диаризатора был контекст на краях.
Сам текст берёт каждый момент ровно из одного чанка (его собственной зоны),
поэтому дублей нет.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from speech_pipeline.domain import Chunk, Span


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Параметры нарезки.

    Attributes:
        chunk_seconds: номинальная длина чанка (его собственной зоны).
        overlap_seconds: сколько звука вокруг разреза делят два соседних чанка.
        search_seconds: как далеко до номинальной границы искать паузу.
        min_pause_seconds: паузы короче не годятся для разреза.
        max_tail_ratio: остаток до ``chunk_seconds * (1 + ratio)`` не режется,
            чтобы последний чанк не оказался крошечным.
    """

    chunk_seconds: float = 600.0
    overlap_seconds: float = 20.0
    search_seconds: float = 90.0
    min_pause_seconds: float = 0.3
    max_tail_ratio: float = 0.3

    def __post_init__(self) -> None:
        if self.chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if self.overlap_seconds < 0:
            raise ValueError("overlap_seconds must be non-negative")
        if not 0 <= self.search_seconds < self.chunk_seconds:
            raise ValueError("search_seconds must be in [0, chunk_seconds)")
        if self.max_tail_ratio < 0:
            raise ValueError("max_tail_ratio must be non-negative")


def find_pauses(speech: Sequence[Span], duration: float, min_pause: float) -> list[Span]:
    """Возвращает паузы между участками речи (включая тишину в начале и в конце).

    Args:
        speech: участки речи в любом порядке, могут пересекаться.
        duration: длина записи в секундах.
        min_pause: паузы короче отбрасываются.

    Returns:
        Паузы, отсортированные по началу.
    """
    pauses: list[Span] = []
    cursor = 0.0
    for span in sorted(speech, key=lambda s: s.start):
        if span.start - cursor >= min_pause:
            pauses.append(Span(cursor, span.start))
        cursor = max(cursor, span.end)
    if duration - cursor >= min_pause:
        pauses.append(Span(cursor, duration))
    return pauses


def _choose_cut(nominal: float, lower: float, pauses: Sequence[Span]) -> float:
    """Выбирает разрез в [lower, nominal]: середина самой длинной паузы, иначе ``nominal``."""
    best: Span | None = None
    best_key = (-1.0, 0.0)
    for pause in pauses:
        clipped = Span(max(pause.start, lower), min(pause.end, nominal))
        if clipped.duration <= 0:
            continue
        # longest pause wins; on a tie the one closer to the nominal boundary
        key = (clipped.duration, clipped.mid)
        if key > best_key:
            best, best_key = clipped, key
    return best.mid if best is not None else nominal


def plan_chunks(duration: float, speech: Sequence[Span], config: ChunkingConfig) -> list[Chunk]:
    """Делит запись на чанки с нахлёстом.

    Args:
        duration: длина записи в секундах.
        speech: участки речи от VAD, разрезы ставятся в паузы между ними.
        config: параметры нарезки.

    Returns:
        Чанки по порядку. Каждый момент записи принадлежит зоне ровно одного чанка.

    Example:
        >>> plan_chunks(100.0, [], ChunkingConfig(chunk_seconds=600.0))[0].keep_end
        100.0
    """
    if duration <= 0:
        return []
    limit = config.chunk_seconds * (1.0 + config.max_tail_ratio)
    pauses = find_pauses(speech, duration, config.min_pause_seconds)

    cuts: list[float] = []
    position = 0.0
    while duration - position > limit:
        nominal = position + config.chunk_seconds
        lower = nominal - config.search_seconds
        position = _choose_cut(nominal, lower, pauses)
        cuts.append(position)

    bounds = [0.0, *cuts, duration]
    half = config.overlap_seconds / 2.0
    return [
        Chunk(
            index=i,
            start=max(0.0, left - half),
            end=min(duration, right + half),
            keep_start=left,
            keep_end=right,
        )
        for i, (left, right) in enumerate(pairwise(bounds))
    ]


def owner_of(chunks: Sequence[Chunk], t: float) -> Chunk:
    """Возвращает чанк, в чьей зоне лежит момент ``t`` (за краями записи берётся крайний).

    Raises:
        ValueError: если ``chunks`` пуст.
    """
    if not chunks:
        raise ValueError("no chunks")
    for chunk in chunks:
        if chunk.owns(t):
            return chunk
    return chunks[0] if t < chunks[0].keep_start else chunks[-1]
