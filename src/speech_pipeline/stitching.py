"""Сопоставление спикеров из разных чанков с глобальными номерами.

Каждый чанк диаризуется отдельно, поэтому «спикер 0» в одном чанке никак не связан
со «спикером 0» в следующем. Реестр хранит по одному центроиду голоса на каждого
глобального спикера на всю запись. Для каждого нового чанка локальные спикеры
сопоставляются с центроидами венгерским алгоритмом по косинусной близости. Два
локальных спикера одного чанка никогда не сливаются в одного глобального: диаризатор
их уже различил. Если лучшая близость ниже порога, заводится новый спикер. Центроиды
обновляются скользящим средним с весом по длительности речи, поэтому номера не
меняются, даже если человек молчит много чанков.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from speech_pipeline.interfaces import Embedding


@dataclass(frozen=True, slots=True)
class StitchingConfig:
    """Параметры глобального сопоставления спикеров.

    Attributes:
        similarity_threshold: минимальная косинусная близость, чтобы признать спикера знакомым.
        max_speakers: верхняя граница числа глобальных спикеров. Когда она достигнута,
            несопоставленный локальный спикер присоединяется к самому похожему, а не
            получает новый номер.
    """

    similarity_threshold: float = 0.5
    max_speakers: int | None = None

    def __post_init__(self) -> None:
        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [-1, 1]")
        if self.max_speakers is not None and self.max_speakers < 1:
            raise ValueError("max_speakers must be at least 1")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    normalized: np.ndarray = vectors / np.maximum(norms, 1e-12)
    return normalized


class SpeakerRegistry:
    """Глобальные центроиды голосов для одной записи."""

    def __init__(self, config: StitchingConfig | None = None) -> None:
        self._config = config or StitchingConfig()
        self._centroids: list[np.ndarray] = []
        self._weights: list[float] = []

    @property
    def num_speakers(self) -> int:
        """Сколько глобальных спикеров найдено к этому моменту."""
        return len(self._centroids)

    def assign(
        self,
        embeddings: Mapping[int, Embedding],
        weights: Mapping[int, float] | None = None,
    ) -> dict[int, int]:
        """Сопоставляет локальных спикеров чанка с глобальными и обновляет центроиды.

        Args:
            embeddings: локальная метка -> эмбеддинг голоса.
            weights: локальная метка -> сколько секунд речи за эмбеддингом.
                По умолчанию 1.0 для каждой.

        Returns:
            Локальная метка -> глобальный номер спикера.
        """
        labels = list(embeddings)
        if not labels:
            return {}
        weights = weights or {}
        local = _normalize(np.stack([np.asarray(embeddings[k], dtype=np.float64) for k in labels]))

        mapping: dict[int, int] = {}
        if self._centroids:
            similarity = local @ _normalize(np.stack(self._centroids)).T
            rows, cols = linear_sum_assignment(similarity, maximize=True)
            for row, col in zip(rows, cols, strict=True):
                if similarity[row, col] >= self._config.similarity_threshold:
                    mapping[labels[row]] = int(col)

        for row, label in enumerate(labels):
            weight = max(float(weights.get(label, 1.0)), 1e-6)
            vector = local[row]
            if label in mapping:
                self._update(mapping[label], vector, weight)
            elif self._is_full():
                mapping[label] = self._closest(vector)
                self._update(mapping[label], vector, weight)
            else:
                mapping[label] = self._add(vector, weight)
        return mapping

    def _is_full(self) -> bool:
        cap = self._config.max_speakers
        return cap is not None and len(self._centroids) >= cap

    def _closest(self, vector: np.ndarray) -> int:
        similarity = _normalize(np.stack(self._centroids)) @ vector
        return int(np.argmax(similarity))

    def _add(self, vector: np.ndarray, weight: float) -> int:
        self._centroids.append(vector.copy())
        self._weights.append(weight)
        return len(self._centroids) - 1

    def _update(self, index: int, vector: np.ndarray, weight: float) -> None:
        total = self._weights[index] + weight
        self._centroids[index] = (
            self._centroids[index] * self._weights[index] + vector * weight
        ) / total
        self._weights[index] = total
