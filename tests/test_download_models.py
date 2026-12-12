"""Тесты загрузчика моделей без сети."""

from __future__ import annotations

import functools
import importlib.util
import shutil
import sys
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

from speech_pipeline.backends.sherpa import AsrSpec

ROOT = Path(__file__).resolve().parents[1]


@functools.cache
def _downloader() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "download_models", ROOT / "scripts" / "download_models.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while the class is created
    sys.modules["download_models"] = module
    spec.loader.exec_module(module)
    return module


def _asr_asset(spec: dict[str, str | int] | None) -> object:
    return _downloader().ModelAsset(
        "toy", "https://example.invalid/sherpa-onnx-toy-asr.tar.bz2", "asr/toy", "MIT", spec
    )


@pytest.fixture
def offline_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Отдаёт локальный архив с одной папкой верхнего уровня вместо скачивания."""
    source = tmp_path / "src" / "sherpa-onnx-toy-asr"
    source.mkdir(parents=True)
    (source / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (source / "encoder.int8.onnx").touch()
    archive = tmp_path / "toy.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tar:
        tar.add(source, arcname=source.name)
    monkeypatch.setattr(_downloader(), "_download",
                        lambda url, dest: shutil.copyfile(archive, dest))
    return archive


def test_fetch_unpacks_archive_and_writes_spec(tmp_path: Path, offline_archive: Path) -> None:
    """Верхняя папка архива убирается, model.json описывает модель."""
    models = tmp_path / "models"
    target = _downloader().fetch(_asr_asset({"type": "nemo_ctc", "feature_dim": 64}), models)
    assert (target / "tokens.txt").is_file(), "files sit directly in asr/toy"
    assert AsrSpec.load(target) == AsrSpec("nemo_ctc", 64)


def test_fetch_existing_folder_gets_spec_without_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Папки от старой версии получают model.json без скачивания."""
    target = tmp_path / "asr" / "toy"
    target.mkdir(parents=True)

    def no_network(url: str, dest: Path) -> None:
        raise AssertionError("must not download an existing model")

    monkeypatch.setattr(_downloader(), "_download", no_network)
    _downloader().fetch(_asr_asset({"type": "whisper", "language": "ru"}), tmp_path)
    assert AsrSpec.load(target) == AsrSpec("whisper", 80, "ru")


def test_fetch_asset_without_spec_writes_no_spec(tmp_path: Path, offline_archive: Path) -> None:
    """Не-ASR модели (сегментация и т.п.) не получают model.json."""
    target = _downloader().fetch(_asr_asset(None), tmp_path / "models")
    assert not (target / "model.json").exists()


def test_every_catalog_asr_model_has_a_loadable_type() -> None:
    """У каждой ASR-модели в каталоге тип, который sherpa-бэкенд умеет загрузить."""
    from speech_pipeline.backends import sherpa

    for name, asset in _downloader().ASR.items():
        assert asset.spec is not None, name
        assert asset.spec["type"] in sherpa._BUILDERS, name
