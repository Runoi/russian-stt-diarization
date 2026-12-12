"""Простые типы данных, общие для всех этапов. Время везде в секундах."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Span:
    """Полуинтервал времени [start, end)."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        """Длина интервала в секундах."""
        return self.end - self.start

    @property
    def mid(self) -> float:
        """Середина интервала."""
        return (self.start + self.end) / 2.0

    def overlap(self, other: Span) -> float:
        """Возвращает длину пересечения с другим интервалом."""
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """Отрезок времени, отданный одному спикеру."""

    start: float
    end: float
    speaker: int

    @property
    def duration(self) -> float:
        """Длина отрезка в секундах."""
        return self.end - self.start

    def shifted(self, offset: float) -> SpeakerTurn:
        """Возвращает копию, сдвинутую на ``offset`` секунд."""
        return SpeakerTurn(self.start + offset, self.end + offset, self.speaker)

    def relabeled(self, speaker: int) -> SpeakerTurn:
        """Возвращает копию с другой меткой спикера."""
        return SpeakerTurn(self.start, self.end, speaker)


@dataclass(frozen=True, slots=True)
class Token:
    """Токен из ответа ASR со временем начала."""

    text: str
    start: float


@dataclass(frozen=True, slots=True)
class Recognition:
    """Ответ ASR на один сегмент, время отсчитывается от начала сегмента."""

    text: str
    tokens: tuple[Token, ...] = ()


@dataclass(frozen=True, slots=True)
class Word:
    """Распознанное слово с абсолютным временем."""

    text: str
    start: float
    end: float

    @property
    def mid(self) -> float:
        """Середина слова."""
        return (self.start + self.end) / 2.0


@dataclass(frozen=True, slots=True)
class LabeledWord:
    """Слово с глобальным номером спикера (-1 значит «неизвестен»)."""

    word: Word
    speaker: int


@dataclass(frozen=True, slots=True)
class Chunk:
    """Часть длинной записи, которую диаризатор обрабатывает отдельно.

    ``start``/``end`` включают нахлёст с соседями; ``keep_start``/``keep_end`` —
    собственная зона чанка, за которую он отвечает в итоговом тексте.
    """

    index: int
    start: float
    end: float
    keep_start: float
    keep_end: float

    def owns(self, t: float) -> bool:
        """True, если момент ``t`` лежит в собственной зоне чанка."""
        return self.keep_start <= t < self.keep_end


@dataclass(frozen=True, slots=True)
class Utterance:
    """Подряд идущие слова одного спикера."""

    speaker: int
    start: float
    end: float
    text: str


@dataclass(slots=True)
class Transcript:
    """Итоговый результат конвейера."""

    duration: float
    utterances: list[Utterance] = field(default_factory=list)
    num_chunks: int = 1

    @property
    def speakers(self) -> list[int]:
        """Отсортированные номера спикеров, которые есть в тексте."""
        return sorted({u.speaker for u in self.utterances})
