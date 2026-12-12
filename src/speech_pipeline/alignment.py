"""Токены ASR -> слова -> спикеры -> реплики."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from speech_pipeline.domain import LabeledWord, Recognition, Span, SpeakerTurn, Utterance, Word

UNKNOWN_SPEAKER = -1


def words_from_recognition(result: Recognition, segment: Span) -> list[Word]:
    """Собирает слова с абсолютным временем из одного распознанного сегмента.

    Если у токенов есть таймкоды, слово начинается на своём первом токене и кончается
    там, где начинается следующее (или в конце сегмента). Без таймкодов слова
    распределяются по сегменту равномерно.

    Args:
        result: ответ ASR, время отсчитывается от начала сегмента.
        segment: положение сегмента в записи.

    Returns:
        Слова по порядку.
    """
    if not result.tokens:
        return _spread_evenly(result.text.split(), segment)

    texts: list[str] = []
    starts: list[float] = []
    new_word = True
    for token in result.tokens:
        # SentencePiece marks a word start with U+2581, char vocabularies use a space
        text = token.text.replace("\u2581", " ")
        if text.startswith(" "):
            new_word = True
        text = text.strip()
        if not text:
            new_word = True
            continue
        if new_word or not texts:
            texts.append(text)
            starts.append(segment.start + token.start)
            new_word = False
        else:
            texts[-1] += text

    words: list[Word] = []
    ends = [*starts[1:], segment.end]
    for text, raw_start, raw_end in zip(texts, starts, ends, strict=True):
        start = min(max(raw_start, segment.start), segment.end)
        words.append(Word(text, start, max(start, min(raw_end, segment.end))))
    return words


def _spread_evenly(texts: Sequence[str], segment: Span) -> list[Word]:
    if not texts:
        return []
    step = segment.duration / len(texts)
    return [
        Word(text, segment.start + i * step, segment.start + (i + 1) * step)
        for i, text in enumerate(texts)
    ]


def assign_speakers(words: Sequence[Word], turns: Sequence[SpeakerTurn]) -> list[LabeledWord]:
    """Отдаёт каждое слово спикеру, с чьим отрезком оно пересекается сильнее всего.

    Слово вне всех отрезков достаётся ближайшему. Если отрезков нет, спикер неизвестен.

    Args:
        words: слова с абсолютным временем.
        turns: отрезки речи с глобальными номерами спикеров.

    Returns:
        Слова со спикерами в том же порядке.
    """
    if not words:
        return []
    if not turns:
        return [LabeledWord(w, UNKNOWN_SPEAKER) for w in words]

    w_start = np.array([w.start for w in words])[:, None]
    w_end = np.array([w.end for w in words])[:, None]
    t_start = np.array([t.start for t in turns])[None, :]
    t_end = np.array([t.end for t in turns])[None, :]

    overlap = np.clip(np.minimum(w_end, t_end) - np.maximum(w_start, t_start), 0.0, None)
    w_mid = (w_start + w_end) / 2.0
    distance = np.maximum(t_start - w_mid, 0.0) + np.maximum(w_mid - t_end, 0.0)
    # overlap first; distance breaks ties for words that touch no turn
    score = overlap - 1e-3 * distance
    best = np.argmax(score, axis=1)
    return [LabeledWord(w, turns[int(i)].speaker) for w, i in zip(words, best, strict=True)]


_SENTENCE_END = (".", "!", "?", "\u2026")


def split_phrases(words: Sequence[LabeledWord], max_pause: float = 0.3) -> list[list[LabeledWord]]:
    """Режет слова на фразы по знакам конца предложения и по паузам.

    Args:
        words: слова со спикерами по порядку.
        max_pause: пауза длиннее этой завершает фразу.

    Returns:
        Непустые фразы по порядку.
    """
    phrases: list[list[LabeledWord]] = []
    current: list[LabeledWord] = []
    for item in words:
        if current and item.word.start - current[-1].word.end > max_pause:
            phrases.append(current)
            current = []
        current.append(item)
        if item.word.text.endswith(_SENTENCE_END):
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return phrases


def smooth_by_phrases(words: Sequence[LabeledWord], max_pause: float = 0.3) -> list[LabeledWord]:
    """Отдаёт всю фразу тому спикеру, который произносит большую её часть.

    Границы диаризации часто сдвинуты на слово-два и режут фразу между спикерами
    («Нет, не | хочу»). Фразы от ASR надёжнее, поэтому спикер выбирается голосованием
    внутри фразы, голос слова весит по его длительности. Метка «неизвестен» побеждает,
    только если других голосов нет.

    Args:
        words: слова со спикерами по порядку.
        max_pause: см. :func:`split_phrases`.

    Returns:
        Те же слова с тем же временем и сглаженными спикерами.
    """
    result: list[LabeledWord] = []
    for phrase in split_phrases(words, max_pause):
        votes: dict[int, float] = {}
        for item in phrase:
            if item.speaker != UNKNOWN_SPEAKER:
                weight = max(item.word.end - item.word.start, 1e-3)
                votes[item.speaker] = votes.get(item.speaker, 0.0) + weight
        winner = max(votes, key=lambda k: votes[k]) if votes else UNKNOWN_SPEAKER
        result.extend(LabeledWord(item.word, winner) for item in phrase)
    return result


def group_utterances(words: Sequence[LabeledWord], max_gap: float = 1.5) -> list[Utterance]:
    """Склеивает подряд идущие слова одного спикера в реплики.

    Args:
        words: слова со спикерами по порядку.
        max_gap: пауза длиннее этой начинает новую реплику даже у того же спикера.

    Returns:
        Реплики по порядку.
    """
    utterances: list[Utterance] = []
    texts: list[str] = []
    current: LabeledWord | None = None
    start = end = 0.0

    for item in words:
        same = current is not None and item.speaker == current.speaker
        if same and item.word.start - end <= max_gap:
            texts.append(item.word.text)
            end = max(end, item.word.end)
            continue
        if current is not None:
            utterances.append(Utterance(current.speaker, start, end, " ".join(texts)))
        current, texts = item, [item.word.text]
        start, end = item.word.start, item.word.end

    if current is not None:
        utterances.append(Utterance(current.speaker, start, end, " ".join(texts)))
    return utterances
