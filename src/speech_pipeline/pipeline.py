"""Весь конвейер: VAD -> нарезка -> диаризация -> сшивка -> ASR -> выравнивание."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from speech_pipeline.alignment import (
    assign_speakers,
    group_utterances,
    smooth_by_phrases,
    words_from_recognition,
)
from speech_pipeline.chunking import ChunkingConfig, owner_of, plan_chunks
from speech_pipeline.domain import Chunk, LabeledWord, Span, SpeakerTurn, Transcript, Word
from speech_pipeline.interfaces import (
    Audio,
    Diarizer,
    Embedding,
    SpeakerEmbedder,
    SpeechRecognizer,
    VoiceActivityDetector,
)
from speech_pipeline.stitching import SpeakerRegistry, StitchingConfig

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Параметры конвейера.

    Attributes:
        chunking: как длинные записи режутся на чанки для диаризации.
        stitching: как спикеры чанков сопоставляются с глобальными.
        max_segment_seconds: участки речи длиннее режутся перед ASR.
        embedding_seconds: сколько речи максимум берётся на эмбеддинг одного спикера.
        max_utterance_gap: пауза, которая делит реплики одного спикера.
        num_speakers: известное число спикеров. Для записи из одного чанка точное,
            для длинных — верхняя граница глобальных спикеров.
        phrase_smoothing: решать спикера по фразе, а не по каждому слову.
        phrase_pause: пауза, которая завершает фразу при сглаживании.
    """

    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    stitching: StitchingConfig = field(default_factory=StitchingConfig)
    max_segment_seconds: float = 20.0
    embedding_seconds: float = 30.0
    max_utterance_gap: float = 1.5
    num_speakers: int | None = None
    phrase_smoothing: bool = True
    phrase_pause: float = 0.3

    def __post_init__(self) -> None:
        if self.num_speakers is not None and self.num_speakers < 1:
            raise ValueError("num_speakers must be at least 1")


def split_long(spans: Sequence[Span], max_seconds: float) -> list[Span]:
    """Делит интервалы длиннее ``max_seconds`` на равные части.

    Args:
        spans: исходные интервалы.
        max_seconds: максимальная длина интервала на выходе.

    Returns:
        Интервалы не длиннее ``max_seconds``.
    """
    result: list[Span] = []
    for span in spans:
        parts = max(1, int(np.ceil(span.duration / max_seconds)))
        step = span.duration / parts
        result.extend(
            Span(span.start + i * step, span.start + (i + 1) * step) for i in range(parts)
        )
    return result


class TranscriptionPipeline:
    """Распознавание речи с разметкой спикеров для записей любой длины.

    Каждый этап подставляется через интерфейс из :mod:`speech_pipeline.interfaces`,
    поэтому конвейер не зависит от рантайма моделей и тестируется на заглушках.
    """

    def __init__(
        self,
        vad: VoiceActivityDetector,
        diarizer: Diarizer,
        embedder: SpeakerEmbedder,
        recognizer: SpeechRecognizer,
        config: PipelineConfig | None = None,
    ) -> None:
        self._vad = vad
        self._diarizer = diarizer
        self._embedder = embedder
        self._recognizer = recognizer
        self._config = config or PipelineConfig()

    def run(
        self,
        samples: Audio,
        sample_rate: int,
        progress: ProgressCallback | None = None,
    ) -> Transcript:
        """Распознаёт сигнал.

        Args:
            samples: моно-сигнал float32.
            sample_rate: частота дискретизации ``samples``.
            progress: вызывается как ``progress(done_chunks, total_chunks)``.

        Returns:
            Результат с репликами, размеченными глобальными номерами спикеров.
        """
        duration = len(samples) / sample_rate
        if duration == 0:
            return Transcript(duration=0.0)

        started = time.perf_counter()
        speech = self._vad.detect(samples, sample_rate)
        chunks = plan_chunks(duration, speech, self._config.chunking)
        logger.info("%.1f s, %d speech spans, %d chunk(s)", duration, len(speech), len(chunks))

        segments_by_chunk: dict[int, list[Span]] = defaultdict(list)
        for span in split_long(speech, self._config.max_segment_seconds):
            segments_by_chunk[owner_of(chunks, span.mid).index].append(span)

        cfg = self._config
        registry = SpeakerRegistry(
            replace(cfg.stitching, max_speakers=cfg.num_speakers)
            if cfg.num_speakers is not None else cfg.stitching
        )
        # an exact count only makes sense when one chunk sees the whole recording
        exact = cfg.num_speakers if len(chunks) == 1 else None
        labeled: list[LabeledWord] = []
        for chunk in chunks:
            turns = self._diarize_chunk(samples, sample_rate, chunk, registry, exact)
            words = self._recognize(samples, sample_rate, segments_by_chunk[chunk.index])
            labeled.extend(assign_speakers(words, turns))
            if progress is not None:
                progress(chunk.index + 1, len(chunks))

        if cfg.phrase_smoothing:
            labeled = smooth_by_phrases(labeled, cfg.phrase_pause)
        utterances = group_utterances(labeled, cfg.max_utterance_gap)
        elapsed = time.perf_counter() - started
        logger.info(
            "done: %d speakers, %d utterances, RTF %.3f",
            registry.num_speakers, len(utterances), elapsed / duration,
        )
        return Transcript(duration=duration, utterances=utterances, num_chunks=len(chunks))

    def _diarize_chunk(
        self,
        samples: Audio,
        sample_rate: int,
        chunk: Chunk,
        registry: SpeakerRegistry,
        num_speakers: int | None,
    ) -> list[SpeakerTurn]:
        """Диаризует один чанк; отрезки возвращает с глобальными номерами и абсолютным временем."""
        piece = _slice(samples, sample_rate, Span(chunk.start, chunk.end))
        local = self._diarizer.diarize(piece, sample_rate, num_speakers)
        turns = [t.shifted(chunk.start) for t in local]
        embeddings, weights = self._speaker_embeddings(samples, sample_rate, turns)
        mapping = registry.assign(embeddings, weights)
        logger.debug("chunk %d: local->global %s", chunk.index, mapping)
        return [t.relabeled(mapping[t.speaker]) for t in turns]

    def _speaker_embeddings(
        self,
        samples: Audio,
        sample_rate: int,
        turns: Sequence[SpeakerTurn],
    ) -> tuple[dict[int, Embedding], dict[int, float]]:
        """Считает эмбеддинг каждого локального спикера по его самым длинным отрезкам."""
        by_speaker: dict[int, list[SpeakerTurn]] = defaultdict(list)
        for turn in turns:
            by_speaker[turn.speaker].append(turn)

        embeddings: dict[int, Embedding] = {}
        weights: dict[int, float] = {}
        for speaker, own in by_speaker.items():
            pieces: list[Audio] = []
            budget = self._config.embedding_seconds
            for turn in sorted(own, key=lambda t: t.duration, reverse=True):
                if budget <= 0:
                    break
                take = min(turn.duration, budget)
                pieces.append(_slice(samples, sample_rate, Span(turn.start, turn.start + take)))
                budget -= take
            embeddings[speaker] = self._embedder.embed(np.concatenate(pieces), sample_rate)
            weights[speaker] = sum(t.duration for t in own)
        return embeddings, weights

    def _recognize(
        self,
        samples: Audio,
        sample_rate: int,
        segments: Sequence[Span],
    ) -> list[Word]:
        words: list[Word] = []
        for segment in segments:
            result = self._recognizer.transcribe(_slice(samples, sample_rate, segment), sample_rate)
            words.extend(words_from_recognition(result, segment))
        return words


def _slice(samples: Audio, sample_rate: int, span: Span) -> Audio:
    """Копирует участок сигнала в память (работает и для memmap)."""
    start = max(0, int(span.start * sample_rate))
    end = min(len(samples), int(np.ceil(span.end * sample_rate)))
    return np.array(samples[start:end], dtype=np.float32)
