"""Скачивает ONNX-модели для speech-pipeline из релизов sherpa-onnx.

Usage:
    python scripts/download_models.py                 # набор по умолчанию
    python scripts/download_models.py --asr giga-am-v3 zipformer-ru
    python scripts/download_models.py --vad ten-vad --embedding titanet-small
    python scripts/download_models.py --all           # всё, для сравнения моделей
    python scripts/download_models.py --list
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("download_models")

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class ModelAsset:
    """Одна скачиваемая модель и папка, куда она распаковывается."""

    name: str
    url: str
    target: str
    license: str
    spec: dict[str, str | int] | None = None

    @property
    def is_archive(self) -> bool:
        return self.url.endswith(".tar.bz2")


SEGMENTATION = ModelAsset(
    "pyannote-segmentation-3.0",
    f"{RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    "segmentation", "MIT")

VAD = {
    "silero": ModelAsset("silero", f"{RELEASES}/asr-models/silero_vad.onnx",
                         "vad/silero_vad.onnx", "MIT"),
    "ten-vad": ModelAsset("ten-vad", f"{RELEASES}/asr-models/ten-vad.onnx",
                          "vad/ten-vad.onnx", "Apache-2.0 with conditions (TEN VAD)"),
}
DEFAULT_VAD = "silero"

_SPEAKER = f"{RELEASES}/speaker-recongition-models"
EMBEDDING = {
    "campplus-voxceleb": ModelAsset(
        "campplus-voxceleb", f"{_SPEAKER}/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        "embedding/campplus_voxceleb.onnx", "Apache-2.0"),
    "campplus-zh-en": ModelAsset(
        "campplus-zh-en",
        f"{_SPEAKER}/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "embedding/campplus_zh_en.onnx", "Apache-2.0"),
    "eres2net-voxceleb": ModelAsset(
        "eres2net-voxceleb", f"{_SPEAKER}/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        "embedding/eres2net_voxceleb.onnx", "Apache-2.0"),
    "resnet34-voxceleb": ModelAsset(
        "resnet34-voxceleb", f"{_SPEAKER}/wespeaker_en_voxceleb_resnet34_LM.onnx",
        "embedding/resnet34_voxceleb.onnx", "CC-BY-4.0 (VoxCeleb)"),
    "titanet-small": ModelAsset(
        "titanet-small", f"{_SPEAKER}/nemo_en_titanet_small.onnx",
        "embedding/titanet_small.onnx", "CC-BY-4.0"),
}
DEFAULT_EMBEDDING = "campplus-voxceleb"

_ASR = f"{RELEASES}/asr-models"
_NEMO_64: dict[str, str | int] = {"type": "nemo_transducer", "feature_dim": 64}
ASR = {
    "giga-am-v4": ModelAsset(
        "giga-am-v4",
        f"{_ASR}/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28.tar.bz2",
        "asr/giga-am-v4", "MIT", _NEMO_64),
    "giga-am-v3": ModelAsset(
        "giga-am-v3",
        f"{_ASR}/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16.tar.bz2",
        "asr/giga-am-v3", "MIT", _NEMO_64),
    "giga-am-v3-ctc": ModelAsset(
        "giga-am-v3-ctc",
        f"{_ASR}/sherpa-onnx-nemo-ctc-punct-giga-am-v3-russian-2025-12-16.tar.bz2",
        "asr/giga-am-v3-ctc", "MIT", {"type": "nemo_ctc", "feature_dim": 64}),
    "zipformer-ru": ModelAsset(
        "zipformer-ru", f"{_ASR}/sherpa-onnx-zipformer-ru-int8-2025-04-20.tar.bz2",
        "asr/zipformer-ru", "Apache-2.0", {"type": "transducer", "feature_dim": 80}),
    "fastconformer-multi": ModelAsset(
        "fastconformer-multi",
        f"{_ASR}/sherpa-onnx-nemo-fast-conformer-transducer-be-de-en-es-fr-hr-it-pl-ru-uk-20k"
        "-int8.tar.bz2",
        "asr/fastconformer-multi", "CC-BY-4.0",
        {"type": "nemo_transducer", "feature_dim": 80}),
    "parakeet-v3": ModelAsset(
        "parakeet-v3", f"{_ASR}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        "asr/parakeet-v3", "CC-BY-4.0", {"type": "nemo_transducer", "feature_dim": 128}),
    "whisper-large-v3": ModelAsset(
        "whisper-large-v3", f"{_ASR}/sherpa-onnx-whisper-large-v3.tar.bz2",
        "asr/whisper-large-v3", "MIT", {"type": "whisper", "language": "ru"}),
    "qwen3-asr": ModelAsset(
        "qwen3-asr", f"{_ASR}/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
        "asr/qwen3-asr", "Apache-2.0", {"type": "qwen3_asr", "feature_dim": 128}),
    "sense-voice": ModelAsset(
        "sense-voice", f"{_ASR}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        "asr/sense-voice", "FunASR model license", {"type": "sense_voice"}),
}
DEFAULT_ASR = "giga-am-v3"


def _download(url: str, dest: Path) -> None:
    logger.info("downloading %s", url)
    with urllib.request.urlopen(url) as response, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, length=1 << 20)


def _unpack(archive: Path, target: Path) -> None:
    """Распаковывает архив с одной папкой верхнего уровня прямо в ``target``."""
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(tmp, filter="data")
        roots = list(Path(tmp).iterdir())
        source = roots[0] if len(roots) == 1 and roots[0].is_dir() else Path(tmp)
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            shutil.move(str(item), target / item.name)


def _write_spec(asset: ModelAsset, target: Path) -> None:
    """Кладёт рядом с ASR-моделью описание, как её загружать (читает sherpa-бэкенд)."""
    if asset.spec is not None and target.is_dir():
        (target / "model.json").write_text(json.dumps(asset.spec), encoding="utf-8")


def fetch(asset: ModelAsset, models_dir: Path, force: bool = False) -> Path:
    """Скачивает модель, если её ещё нет.

    Args:
        asset: что скачать.
        models_dir: корневая папка моделей.
        force: скачать заново, даже если модель уже есть.

    Returns:
        Путь к распакованному файлу или папке.
    """
    target = models_dir / asset.target
    if target.exists() and not force:
        logger.info("%s: already present", asset.name)
        _write_spec(asset, target)
        return target
    if target.exists():
        shutil.rmtree(target) if target.is_dir() else target.unlink()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_file = Path(tmp) / Path(asset.url).name
        _download(asset.url, tmp_file)
        if asset.is_archive:
            _unpack(tmp_file, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp_file), target)
    _write_spec(asset, target)
    logger.info("%s: ready (%s license)", asset.name, asset.license)
    return target


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--asr", nargs="+", choices=sorted(ASR), default=[DEFAULT_ASR])
    parser.add_argument("--vad", nargs="+", choices=sorted(VAD), default=[DEFAULT_VAD])
    parser.add_argument("--embedding", nargs="+", choices=sorted(EMBEDDING),
                        default=[DEFAULT_EMBEDDING])
    parser.add_argument("--all", action="store_true", help="download every model listed")
    parser.add_argument("--force", action="store_true", help="re-download existing models")
    parser.add_argument("--list", action="store_true", help="show available models and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.list:
        for group, assets in (("vad", VAD), ("embedding", EMBEDDING), ("asr", ASR)):
            for asset in assets.values():
                logger.info("%-10s %-22s %-24s %s", group, asset.name, asset.license, asset.url)
        return 0

    if args.all:
        selected = [*VAD.values(), *EMBEDDING.values(), *ASR.values()]
    else:
        selected = [
            *(VAD[n] for n in args.vad),
            *(EMBEDDING[n] for n in args.embedding),
            *(ASR[n] for n in args.asr),
        ]
    try:
        for asset in [SEGMENTATION, *selected]:
            fetch(asset, args.models_dir, args.force)
    except (OSError, tarfile.TarError) as exc:
        logger.error("download failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
