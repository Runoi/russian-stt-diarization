"""Интерфейсы моделей. Конвейер зависит только от них."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

from speech_pipeline.domain import Recognition, Span, SpeakerTurn

Audio = npt.NDArray[np.float32]
Embedding = npt.NDArray[np.float32]


class VoiceActivityDetector(Protocol):
    """Находит участки речи в моно-сигнале."""

    def detect(self, samples: Audio, sample_rate: int) -> list[Span]:
        """Возвращает участки речи, отсортированные по началу."""
        ...


class Diarizer(Protocol):
    """Делит не слишком длинный сигнал на отрезки спикеров с локальными метками."""

    def diarize(
        self, samples: Audio, sample_rate: int, num_speakers: int | None = None
    ) -> list[SpeakerTurn]:
        """Возвращает отрезки от начала ``samples``; метки локальные.

        ``num_speakers`` — точное число спикеров, если известно, иначе None.
        """
        ...


class SpeakerEmbedder(Protocol):
    """Превращает речь одного спикера в эмбеддинг голоса фиксированного размера."""

    def embed(self, samples: Audio, sample_rate: int) -> Embedding:
        """Возвращает одномерный вектор эмбеддинга."""
        ...


class SpeechRecognizer(Protocol):
    """Распознаёт короткий сегмент речи."""

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        """Возвращает текст и, если модель умеет, таймкоды токенов."""
        ...
