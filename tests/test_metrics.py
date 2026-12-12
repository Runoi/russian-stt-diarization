"""Тесты метрик качества."""

import pytest

from speech_pipeline.domain import SpeakerTurn
from speech_pipeline.metrics import (
    latin_word_ratio,
    normalize_text,
    speaker_error_rate,
    word_error_rate,
)


def test_word_error_rate_ignores_case_and_punctuation() -> None:
    assert word_error_rate("Hello, world!", "hello world") == 0.0


def test_word_error_rate_counts_edits() -> None:
    assert word_error_rate("a b c d", "a c d e") == pytest.approx(0.5)


def test_word_error_rate_empty_reference() -> None:
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "x") == 1.0


def test_normalize_text_merges_yo() -> None:
    assert normalize_text("Ёж") == normalize_text("еж")


def test_speaker_error_rate_label_permutation_is_free() -> None:
    ref = [SpeakerTurn(0, 5, 0), SpeakerTurn(5, 10, 1)]
    hyp = [SpeakerTurn(0, 5, 7), SpeakerTurn(5, 10, 3)]
    assert speaker_error_rate(ref, hyp) == pytest.approx(0.0, abs=1e-3)


def test_speaker_error_rate_merged_speakers() -> None:
    ref = [SpeakerTurn(0, 5, 0), SpeakerTurn(5, 10, 1)]
    hyp = [SpeakerTurn(0, 10, 0)]
    assert speaker_error_rate(ref, hyp) == pytest.approx(0.5, abs=1e-2)


def test_speaker_error_rate_missed_speech_counts() -> None:
    ref = [SpeakerTurn(0, 10, 0)]
    hyp = [SpeakerTurn(0, 8, 0)]
    assert speaker_error_rate(ref, hyp) == pytest.approx(0.2, abs=1e-2)


def test_latin_word_ratio_counts_english_words() -> None:
    """Слова латиницей считаются от общего числа слов."""
    assert latin_word_ratio("Да, Okay! Yeah, пошли.") == pytest.approx(0.5)


def test_latin_word_ratio_empty_text_is_zero() -> None:
    """Пустой текст не приводит к делению на ноль."""
    assert latin_word_ratio("") == 0.0
