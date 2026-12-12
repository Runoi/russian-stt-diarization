"""Тесты нарезки на чанки."""

from itertools import pairwise

import pytest

from speech_pipeline.chunking import ChunkingConfig, find_pauses, owner_of, plan_chunks
from speech_pipeline.domain import Span

CFG = ChunkingConfig(chunk_seconds=100.0, overlap_seconds=10.0, search_seconds=30.0,
                     min_pause_seconds=0.3, max_tail_ratio=0.25)


def _dense_speech(duration: float, pause_at: dict[float, float]) -> list[Span]:
    """Речь везде, кроме пауз {начало: длина}."""
    spans, cursor = [], 0.0
    for start, length in sorted(pause_at.items()):
        spans.append(Span(cursor, start))
        cursor = start + length
    spans.append(Span(cursor, duration))
    return spans


def test_plan_chunks_short_recording_single_chunk() -> None:
    chunks = plan_chunks(110.0, [Span(0, 110)], CFG)
    assert len(chunks) == 1, "remainder within tail ratio must not be split"
    assert (chunks[0].start, chunks[0].end) == (0.0, 110.0)


def test_plan_chunks_empty_recording_returns_nothing() -> None:
    assert plan_chunks(0.0, [], CFG) == []


def test_plan_chunks_keep_windows_tile_recording() -> None:
    chunks = plan_chunks(1000.0, [], CFG)
    assert chunks[0].keep_start == 0.0 and chunks[-1].keep_end == 1000.0
    for left, right in pairwise(chunks):
        assert left.keep_end == right.keep_start, "keep windows must be contiguous"
        assert left.end - right.start == pytest.approx(CFG.overlap_seconds)


def test_plan_chunks_cuts_in_longest_pause_before_boundary() -> None:
    # pauses near the first boundary (100 s): a short one and a longer one
    speech = _dense_speech(300.0, {80.0: 0.5, 90.0: 2.0, 150.0: 1.0})
    chunks = plan_chunks(300.0, speech, CFG)
    assert chunks[0].keep_end == pytest.approx(91.0), "cut must be mid of the longest pause"


def test_plan_chunks_without_pause_cuts_at_nominal() -> None:
    chunks = plan_chunks(300.0, [Span(0, 300)], CFG)
    assert chunks[0].keep_end == pytest.approx(100.0)


def test_plan_chunks_never_exceed_limit() -> None:
    speech = _dense_speech(5000.0, {float(t): 1.0 for t in range(37, 5000, 53)})
    limit = CFG.chunk_seconds * (1 + CFG.max_tail_ratio)
    for chunk in plan_chunks(5000.0, speech, CFG):
        assert chunk.keep_end - chunk.keep_start <= limit + 1e-9


def test_find_pauses_merges_overlapping_speech() -> None:
    pauses = find_pauses([Span(1, 3), Span(2, 4), Span(6, 7)], 8.0, 0.3)
    assert pauses == [Span(0, 1), Span(4, 6), Span(7, 8)]


def test_owner_of_clamps_out_of_range() -> None:
    chunks = plan_chunks(1000.0, [], CFG)
    assert owner_of(chunks, 1000.0) is chunks[-1]
    assert owner_of(chunks, 150.0).keep_start <= 150.0 < owner_of(chunks, 150.0).keep_end


def test_config_rejects_search_longer_than_chunk() -> None:
    with pytest.raises(ValueError, match="search_seconds"):
        ChunkingConfig(chunk_seconds=10.0, search_seconds=10.0)
