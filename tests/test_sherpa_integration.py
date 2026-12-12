"""Сквозной прогон на настоящих моделях sherpa-onnx.

Пропускается, если нет моделей по умолчанию (``scripts/download_models.py``) и демо-диалога
(``scripts/make_demo.py``), поэтому CI без моделей остаётся зелёным.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speech_pipeline.audio import DecodedAudio
from speech_pipeline.domain import SpeakerTurn
from speech_pipeline.interfaces import Audio
from speech_pipeline.metrics import speaker_error_rate, word_error_rate
from speech_pipeline.pipeline import PipelineConfig, TranscriptionPipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DEMO = ROOT / "demo" / "dialogue.wav"
REFERENCE = ROOT / "demo" / "dialogue.reference.json"
SECONDS = 53.0  # first eight turns of the demo, three voices

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (MODELS / "asr" / "giga-am-v4").is_dir() or not DEMO.is_file(),
        reason="models or demo dialogue not downloaded",
    ),
]


@pytest.fixture(scope="module")
def models() -> object:
    from speech_pipeline.backends.sherpa import ModelPaths, load_models

    # synthetic Piper voices need a lower threshold than real speech (docs/benchmarks.md)
    return load_models(ModelPaths.discover(MODELS, "giga-am-v4"), cluster_threshold=0.75)


@pytest.fixture(scope="module")
def audio() -> Audio:
    with DecodedAudio(DEMO) as decoded:
        return np.array(decoded.samples[: int(SECONDS * decoded.sample_rate)])


@pytest.fixture(scope="module")
def reference() -> list[dict[str, object]]:
    turns = json.loads(REFERENCE.read_text(encoding="utf-8"))["turns"]
    return [t for t in turns if float(t["end"]) <= SECONDS]


def _pipeline(models: object, num_speakers: int | None = None) -> TranscriptionPipeline:
    m = models
    return TranscriptionPipeline(
        m.vad, m.diarizer, m.embedder, m.recognizer,  # type: ignore[attr-defined]
        PipelineConfig(num_speakers=num_speakers),
    )


def test_real_models_transcribe_and_separate_three_voices(
    models: object, audio: Audio, reference: list[dict[str, object]]
) -> None:
    """Текст почти точный, три синтетических голоса получают три метки."""
    transcript = _pipeline(models).run(audio, 16000)
    text = " ".join(u.text for u in transcript.utterances)
    ref_turns = [SpeakerTurn(float(t["start"]), float(t["end"]), int(t["speaker"]))
                 for t in reference]
    hyp_turns = [SpeakerTurn(u.start, u.end, u.speaker) for u in transcript.utterances]
    assert word_error_rate(" ".join(str(t["text"]) for t in reference), text) < 0.05
    assert len(transcript.speakers) == 3
    assert speaker_error_rate(ref_turns, hyp_turns) < 0.25


def test_real_diarizer_switches_between_exact_and_free_count(
    models: object, audio: Audio
) -> None:
    """Один и тот же диаризатор делит ровно на N спикеров по запросу и потом снова сам."""
    diarizer = models.diarizer  # type: ignore[attr-defined]

    def labels(num_speakers: int | None) -> int:
        return len({t.speaker for t in diarizer.diarize(audio, 16000, num_speakers)})

    assert labels(None) == 3
    assert labels(2) == 2
    assert labels(None) == 3, "the exact count must not stick to later calls"
