"""Тесты командной строки: коды выхода, сообщения, выходные файлы."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from speech_pipeline.backends import sherpa
from speech_pipeline.cli import main
from speech_pipeline.domain import Recognition, Span, SpeakerTurn
from speech_pipeline.interfaces import Audio, Embedding

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not found")


class OneSpeakerModels:
    """Заглушка рантайма: весь файл — один спикер, который говорит одно слово."""

    def detect(self, samples: Audio, sample_rate: int) -> list[Span]:
        return [Span(0.0, len(samples) / sample_rate)]

    def diarize(
        self, samples: Audio, sample_rate: int, num_speakers: int | None = None
    ) -> list[SpeakerTurn]:
        return [SpeakerTurn(0.0, len(samples) / sample_rate, 0)]

    def embed(self, samples: Audio, sample_rate: int) -> Embedding:
        return np.ones(4, dtype=np.float32)

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        return Recognition("привет")


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменяет поиск и загрузку моделей — единственное, чему нужны файлы моделей."""
    fake = OneSpeakerModels()
    models = SimpleNamespace(vad=fake, diarizer=fake, embedder=fake, recognizer=fake)
    monkeypatch.setattr(sherpa.ModelPaths, "discover", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(sherpa, "load_models", lambda *a, **k: models)


def _tone(path: Path, seconds: float = 2.0) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         str(path)],
        check=True,
    )
    return path


def test_invalid_options_rejected_before_loading_models(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """О неверной опции сообщается как о ней, даже если моделей нет."""
    with caplog.at_level(logging.ERROR):
        code = main(["talk.wav", "-n", "0", "--models-dir", str(tmp_path)])
    assert code == 2
    assert "num_speakers must be at least 1" in caplog.text


@needs_ffmpeg
@pytest.mark.usefixtures("fake_models")
def test_one_broken_file_does_not_stop_the_others(tmp_path: Path) -> None:
    """Нечитаемый файл даёт код 1, а нормальный всё равно записывается."""
    good = _tone(tmp_path / "good.wav")
    broken = tmp_path / "broken.wav"
    broken.write_text("not audio", encoding="utf-8")
    out = tmp_path / "out"
    code = main([str(broken), str(good), "-o", str(out), "-f", "json,txt"])
    assert code == 1
    data = json.loads((out / "good.json").read_text(encoding="utf-8"))
    assert [u["text"] for u in data["utterances"]] == ["привет"]
    assert (out / "good.txt").is_file()
    assert not (out / "broken.json").exists()


@pytest.mark.parametrize(
    ("option", "value"), [("--vad", "ten-vad"), ("--embedding", "titanet_small"),
                          ("--asr", "whisper-large-v3")],
)
def test_missing_model_is_named_and_exit_code_is_2(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, option: str, value: str
) -> None:
    """Модель из командной строки ищется и называется в сообщении, если её нет."""
    for name in ("vad/silero_vad.onnx", "segmentation/model.int8.onnx",
                 "embedding/campplus_voxceleb.onnx", "asr/giga-am-v4/tokens.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    with caplog.at_level(logging.ERROR):
        code = main(["talk.wav", "--models-dir", str(tmp_path), option, value])
    assert code == 2
    assert value in caplog.text
