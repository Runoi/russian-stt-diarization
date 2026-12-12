"""Метрики качества: WER и доля времени с неверным спикером."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from speech_pipeline.domain import SpeakerTurn

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_LATIN_WORD = re.compile(r"^[a-z]+$")


def normalize_text(text: str) -> list[str]:
    """Приводит к нижнему регистру, убирает пунктуацию, ё считает за е, делит на слова."""
    text = text.lower().replace("ё", "е")
    return _NON_WORD.sub(" ", text).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER: (S + D + I) / N после :func:`normalize_text`.

    Args:
        reference: эталонный текст.
        hypothesis: распознанный текст.

    Returns:
        WER; 0.0 для двух пустых текстов, 1.0 для пустого эталона и непустой гипотезы.

    Example:
        >>> word_error_rate("a b c", "a x c")
        0.3333333333333333
    """
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            )
        previous = current
    return previous[-1] / len(ref)


def latin_word_ratio(text: str) -> float:
    """Доля слов, написанных латиницей.

    На русских записях без эталона так видно слова, которые модель выдумала
    по-английски (например, на смехе или шуме).

    Args:
        text: распознанный текст.

    Returns:
        Доля в [0, 1]; 0.0 для пустого текста.

    Example:
        >>> latin_word_ratio("Да, okay, пошли")
        0.3333333333333333
    """
    words = normalize_text(text)
    if not words:
        return 0.0
    return sum(bool(_LATIN_WORD.match(w)) for w in words) / len(words)


def speaker_error_rate(
    reference: Sequence[SpeakerTurn],
    hypothesis: Sequence[SpeakerTurn],
    resolution: float = 0.01,
) -> float:
    """Доля эталонного времени речи, отданного не тому спикеру.

    Метки гипотезы сопоставляются с эталонными один к одному так, чтобы совпадающего
    времени было больше всего (венгерский алгоритм), как в слагаемом confusion у DER.
    Время, где у гипотезы нет спикера, тоже считается ошибкой.

    Args:
        reference: эталонные отрезки.
        hypothesis: предсказанные отрезки (метки любые).
        resolution: шаг временной сетки в секундах.

    Returns:
        Ошибка в [0, 1]; 0.0, если в эталоне нет речи.
    """
    if not reference:
        return 0.0
    end = max(t.end for t in [*reference, *hypothesis])
    frames = int(np.ceil(end / resolution)) + 1

    def rasterize(turns: Sequence[SpeakerTurn]) -> tuple[np.ndarray, list[int]]:
        labels = sorted({t.speaker for t in turns})
        grid = np.full(frames, -1, dtype=np.int64)
        for turn in turns:
            grid[int(turn.start / resolution):int(turn.end / resolution)] = labels.index(
                turn.speaker
            )
        return grid, labels

    ref_grid, ref_labels = rasterize(reference)
    hyp_grid, hyp_labels = rasterize(hypothesis)
    speech = ref_grid >= 0
    total = int(speech.sum())
    if total == 0:
        return 0.0

    both = speech & (hyp_grid >= 0)
    agreement = np.zeros((len(ref_labels), max(1, len(hyp_labels))), dtype=np.int64)
    np.add.at(agreement, (ref_grid[both], hyp_grid[both]), 1)
    rows, cols = linear_sum_assignment(agreement, maximize=True)
    correct = int(agreement[rows, cols].sum())
    return 1.0 - correct / total
