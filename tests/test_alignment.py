"""Тесты сборки слов и привязки их к спикерам."""

import pytest

from speech_pipeline.alignment import (
    UNKNOWN_SPEAKER,
    assign_speakers,
    group_utterances,
    smooth_by_phrases,
    split_phrases,
    words_from_recognition,
)
from speech_pipeline.domain import LabeledWord, Recognition, Span, SpeakerTurn, Token, Word

SP = "▁"


def test_words_from_sentencepiece_tokens() -> None:
    result = Recognition("hello world", (
        Token(f"{SP}hel", 0.0), Token("lo", 0.2), Token(f"{SP}wor", 0.5), Token("ld", 0.7),
    ))
    words = words_from_recognition(result, Span(10.0, 11.0))
    assert [w.text for w in words] == ["hello", "world"]
    assert (words[0].start, words[0].end) == (10.0, 10.5)
    assert words[1].end == 11.0, "last word ends at the segment end"


def test_words_from_char_tokens_with_space_separator() -> None:
    tokens = tuple(Token(ch, i * 0.1) for i, ch in enumerate("ab cd"))
    words = words_from_recognition(Recognition("ab cd", tokens), Span(0.0, 1.0))
    assert [w.text for w in words] == ["ab", "cd"]
    assert words[1].start == pytest.approx(0.3)


def test_words_without_timestamps_spread_evenly() -> None:
    words = words_from_recognition(Recognition("one two"), Span(2.0, 4.0))
    assert [(w.start, w.end) for w in words] == [(2.0, 3.0), (3.0, 4.0)]


def test_assign_speakers_by_max_overlap() -> None:
    turns = [SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(0.8, 2.0, 1)]
    words = [Word("a", 0.1, 0.5), Word("b", 0.7, 1.6)]
    assert [lw.speaker for lw in assign_speakers(words, turns)] == [0, 1]


def test_assign_speakers_word_outside_turns_goes_to_nearest() -> None:
    turns = [SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(5.0, 6.0, 1)]
    assert assign_speakers([Word("x", 4.0, 4.5)], turns)[0].speaker == 1


def test_assign_speakers_no_turns_unknown() -> None:
    assert assign_speakers([Word("x", 0, 1)], [])[0].speaker == UNKNOWN_SPEAKER


def test_group_utterances_splits_on_speaker_and_gap() -> None:
    words = [
        LabeledWord(Word("a", 0.0, 0.5), 0),
        LabeledWord(Word("b", 0.6, 1.0), 0),
        LabeledWord(Word("c", 1.1, 1.5), 1),
        LabeledWord(Word("d", 9.0, 9.5), 1),
    ]
    utterances = group_utterances(words, max_gap=2.0)
    assert [(u.speaker, u.text) for u in utterances] == [(0, "a b"), (1, "c"), (1, "d")]
    assert (utterances[0].start, utterances[0].end) == (0.0, 1.0)


def _lw(text: str, start: float, speaker: int, length: float = 0.4) -> LabeledWord:
    return LabeledWord(Word(text, start, start + length), speaker)


def test_split_phrases_on_punctuation_and_pause() -> None:
    words = [_lw("a", 0.0, 0), _lw("b.", 0.4, 0), _lw("c", 0.8, 0), _lw("d", 2.0, 0)]
    assert [[w.word.text for w in p] for p in split_phrases(words, 0.3)] == [
        ["a", "b."], ["c"], ["d"],
    ]


def test_smooth_by_phrases_fixes_boundary_word() -> None:
    # "No, I | don't." - the diarizer moved the last word to the next speaker
    words = [_lw("No,", 0.0, 0), _lw("I", 0.4, 0), _lw("don't.", 0.8, 1),
             _lw("Why?", 1.2, 1)]
    assert [w.speaker for w in smooth_by_phrases(words)] == [0, 0, 0, 1]


def test_smooth_by_phrases_unknown_loses_to_known() -> None:
    words = [_lw("a", 0.0, UNKNOWN_SPEAKER, 2.0), _lw("b.", 2.0, 3, 0.1)]
    assert {w.speaker for w in smooth_by_phrases(words)} == {3}


def test_smooth_by_phrases_keeps_timing() -> None:
    words = [_lw("a", 0.0, 0), _lw("b", 0.4, 1, 0.1)]
    smoothed = smooth_by_phrases(words)
    assert [w.word for w in smoothed] == [w.word for w in words]
