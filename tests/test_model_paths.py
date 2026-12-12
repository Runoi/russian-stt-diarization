"""Тесты поиска моделей в раскладке от download_models.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from speech_pipeline.backends.sherpa import ModelNotFoundError, ModelPaths


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    """Папка моделей с двумя VAD, двумя моделями эмбеддингов и одной ASR (пустые файлы)."""
    for name in ("vad/silero_vad.onnx", "vad/ten-vad.onnx", "segmentation/model.int8.onnx",
                 "embedding/campplus_voxceleb.onnx", "embedding/titanet_small.onnx",
                 "asr/giga-am-v4/tokens.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    return tmp_path


def test_discover_defaults_to_silero_and_campplus(models_dir: Path) -> None:
    """Без явных имён берутся модели по умолчанию."""
    paths = ModelPaths.discover(models_dir, "giga-am-v4")
    assert paths.vad.name == "silero_vad.onnx"
    assert paths.embedding.name == "campplus_voxceleb.onnx"
    assert paths.asr_dir == models_dir / "asr" / "giga-am-v4"


def test_discover_accepts_names_with_and_without_extension(models_dir: Path) -> None:
    """'ten-vad.onnx' и 'ten-vad' выбирают один и тот же файл."""
    with_ext = ModelPaths.discover(models_dir, "giga-am-v4", "ten-vad.onnx", "titanet_small")
    without_ext = ModelPaths.discover(models_dir, "giga-am-v4", "ten-vad", "titanet_small.onnx")
    assert with_ext.vad == without_ext.vad == models_dir / "vad" / "ten-vad.onnx"
    assert with_ext.embedding == without_ext.embedding


def test_discover_missing_model_names_the_file(models_dir: Path) -> None:
    """Опечатка в имени модели сообщается с этим именем."""
    with pytest.raises(ModelNotFoundError, match="resnet34"):
        ModelPaths.discover(models_dir, "giga-am-v4", embedding="resnet34")


def test_discover_missing_asr_folder(models_dir: Path) -> None:
    """Нескачанная ASR-модель сообщается."""
    with pytest.raises(ModelNotFoundError, match="whisper"):
        ModelPaths.discover(models_dir, "whisper")
