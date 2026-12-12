"""Тесты глобального сопоставления спикеров."""

import numpy as np
import pytest

from speech_pipeline.stitching import SpeakerRegistry, StitchingConfig

A = np.array([1.0, 0.0, 0.0], dtype=np.float32)
B = np.array([0.0, 1.0, 0.0], dtype=np.float32)
C = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def test_assign_first_chunk_creates_speakers() -> None:
    registry = SpeakerRegistry()
    assert registry.assign({0: A, 1: B}) == {0: 0, 1: 1}
    assert registry.num_speakers == 2


def test_assign_swapped_local_labels_map_back() -> None:
    registry = SpeakerRegistry()
    registry.assign({0: A, 1: B})
    # next chunk: the diarizer called them the other way round, with some noise
    mapping = registry.assign({0: B + 0.1 * A, 1: A + 0.1 * C})
    assert mapping == {0: 1, 1: 0}


def test_assign_unseen_voice_gets_new_id() -> None:
    registry = SpeakerRegistry(StitchingConfig(similarity_threshold=0.6))
    registry.assign({0: A})
    assert registry.assign({0: A, 1: C}) == {0: 0, 1: 1}


def test_assign_two_locals_never_share_global() -> None:
    registry = SpeakerRegistry()
    registry.assign({0: A})
    mapping = registry.assign({0: A, 1: A + 0.05 * B})
    assert len(set(mapping.values())) == 2, "diarizer-separated speakers must stay separate"


def test_assign_speaker_returns_after_long_absence() -> None:
    registry = SpeakerRegistry()
    registry.assign({0: A, 1: B})
    for _ in range(5):
        registry.assign({0: B})
    assert registry.assign({0: A}) == {0: 0}


def test_assign_empty_chunk() -> None:
    assert SpeakerRegistry().assign({}) == {}


def test_config_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError):
        StitchingConfig(similarity_threshold=2.0)


def test_assign_max_speakers_joins_closest() -> None:
    registry = SpeakerRegistry(StitchingConfig(similarity_threshold=0.9, max_speakers=2))
    registry.assign({0: A, 1: B})
    mapping = registry.assign({0: C + 0.3 * B})
    assert mapping == {0: 1} and registry.num_speakers == 2


def test_assign_max_speakers_within_first_chunk() -> None:
    registry = SpeakerRegistry(StitchingConfig(max_speakers=1))
    assert registry.assign({0: A, 1: B + 0.2 * A}) == {0: 0, 1: 0}


def test_config_rejects_zero_max_speakers() -> None:
    with pytest.raises(ValueError, match="max_speakers"):
        StitchingConfig(max_speakers=0)
