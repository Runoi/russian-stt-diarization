"""Сквозной тест конвейера на синтетической «записи» с заглушками моделей.

Каждый спикер — постоянный уровень амплитуды, тишина — ноль. Заглушка диаризатора
видит только свой чанк и придумывает свои (перемешанные) метки, поэтому тест
проверяет, что нарезка и сшивка восстанавливают согласованных глобальных спикеров
на длинной записи.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from speech_pipeline.chunking import ChunkingConfig
from speech_pipeline.domain import Recognition, Span, SpeakerTurn, Token
from speech_pipeline.interfaces import Audio, Embedding
from speech_pipeline.output import to_json, to_srt, to_text
from speech_pipeline.pipeline import PipelineConfig, TranscriptionPipeline, split_long

SR = 100  # tiny sample rate keeps the test fast
LEVELS = (0.2, 0.5, 0.8)  # speaker k speaks at amplitude LEVELS[k]


def _speaker_of(level: float) -> int:
    return int(np.argmin([abs(level - x) for x in LEVELS]))


def _runs(samples: Audio, sample_rate: int) -> list[tuple[float, float, int]]:
    """Участки постоянного уровня как (начало, конец, спикер); тишина пропускается."""
    runs: list[tuple[float, float, int]] = []
    edges = np.flatnonzero(np.diff(samples)) + 1
    bounds = [0, *edges.tolist(), len(samples)]
    for a, b in pairwise(bounds):
        if samples[a] > 0:
            runs.append((a / sample_rate, b / sample_rate, _speaker_of(float(samples[a]))))
    return runs


class FakeVad:
    def detect(self, samples: Audio, sample_rate: int) -> list[Span]:
        return [Span(a, b) for a, b, _ in _runs(samples, sample_rate)]


class FakeDiarizer:
    """Нумерует спикеров в обратном порядке появления: метки нестабильны между чанками."""

    def __init__(self) -> None:
        self.calls = 0
        self.num_speakers_seen: list[int | None] = []

    def diarize(
        self, samples: Audio, sample_rate: int, num_speakers: int | None = None
    ) -> list[SpeakerTurn]:
        self.calls += 1
        self.num_speakers_seen.append(num_speakers)
        runs = _runs(samples, sample_rate)
        order = list(dict.fromkeys(s for _, _, s in runs))[::-1]
        return [SpeakerTurn(a, b, order.index(s)) for a, b, s in runs]


class FakeEmbedder:
    def embed(self, samples: Audio, sample_rate: int) -> Embedding:
        vec = np.full(len(LEVELS), 0.05, dtype=np.float32)
        vec[_speaker_of(float(np.median(samples)))] = 1.0
        return vec


class FakeRecognizer:
    """Одно слово на секунду речи: ``s<speaker>``."""

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        speaker = _speaker_of(float(np.median(samples)))
        seconds = max(1, int(len(samples) / sample_rate))
        tokens = tuple(Token(f"▁s{speaker}", float(i)) for i in range(seconds))
        return Recognition(" ".join(t.text for t in tokens), tokens)


def _conversation(script: list[tuple[int, float]], pause: float = 1.0) -> Audio:
    parts = []
    for speaker, seconds in script:
        parts.append(np.full(int(seconds * SR), LEVELS[speaker], dtype=np.float32))
        parts.append(np.zeros(int(pause * SR), dtype=np.float32))
    return np.concatenate(parts)


def _pipeline(
    diarizer: FakeDiarizer, chunk_seconds: float, num_speakers: int | None = None
) -> TranscriptionPipeline:
    config = PipelineConfig(
        num_speakers=num_speakers,
        chunking=ChunkingConfig(chunk_seconds=chunk_seconds, overlap_seconds=4.0,
                                search_seconds=10.0),
        max_segment_seconds=5.0,
    )
    return TranscriptionPipeline(FakeVad(), diarizer, FakeEmbedder(), FakeRecognizer(), config)


def test_run_long_recording_keeps_speaker_ids_across_chunks() -> None:
    script = [(0, 8), (1, 6), (0, 4), (2, 7), (1, 9), (0, 5)] * 6
    diarizer = FakeDiarizer()
    transcript = _pipeline(diarizer, chunk_seconds=30.0).run(_conversation(script), SR)

    assert diarizer.calls > 3, "recording must be processed in several chunks"
    assert transcript.num_chunks == diarizer.calls
    assert len(transcript.speakers) == 3
    for utt in transcript.utterances:
        words = set(utt.text.split())
        assert len(words) == 1, f"utterance mixes speakers: {utt.text}"
    # global id is consistent: the same voice always gets the same label
    voice_to_id = {}
    for utt in transcript.utterances:
        voice_to_id.setdefault(utt.text.split()[0], set()).add(utt.speaker)
    assert all(len(ids) == 1 for ids in voice_to_id.values()), voice_to_id


def test_run_no_word_lost_or_duplicated_at_cuts() -> None:
    script = [(0, 8), (1, 6), (2, 4)] * 10
    transcript = _pipeline(FakeDiarizer(), chunk_seconds=25.0).run(_conversation(script), SR)
    total_words = sum(len(u.text.split()) for u in transcript.utterances)
    assert total_words == sum(int(s) for _, s in script)


def test_run_empty_audio() -> None:
    transcript = _pipeline(FakeDiarizer(), 30.0).run(np.zeros(0, dtype=np.float32), SR)
    assert transcript.utterances == [] and transcript.duration == 0.0


def test_outputs_render() -> None:
    transcript = _pipeline(FakeDiarizer(), 30.0).run(_conversation([(0, 3), (1, 2)]), SR)
    assert '"Speaker 1"' in to_json(transcript)
    assert to_text(transcript).startswith("[00:00:00] Speaker 1: s0")
    assert "00:00:00,000 -->" in to_srt(transcript)


def test_split_long_respects_limit() -> None:
    parts = split_long([Span(0.0, 12.0), Span(20.0, 21.0)], 5.0)
    assert len(parts) == 4 and all(p.duration <= 5.0 for p in parts)


def test_run_num_speakers_exact_only_for_single_chunk() -> None:
    short, long = FakeDiarizer(), FakeDiarizer()
    _pipeline(short, 300.0, num_speakers=2).run(_conversation([(0, 3), (1, 2)]), SR)
    _pipeline(long, 30.0, num_speakers=2).run(_conversation([(0, 8), (1, 6)] * 6), SR)
    assert short.num_speakers_seen == [2]
    assert set(long.num_speakers_seen) == {None}, "chunks must not be forced to N speakers"


def test_run_num_speakers_caps_global_speakers() -> None:
    script = [(0, 8), (1, 6), (2, 7)] * 6
    transcript = _pipeline(FakeDiarizer(), 30.0, num_speakers=2).run(_conversation(script), SR)
    assert len(transcript.speakers) <= 2


def test_config_rejects_zero_speakers() -> None:
    import pytest

    with pytest.raises(ValueError, match="num_speakers"):
        PipelineConfig(num_speakers=0)
