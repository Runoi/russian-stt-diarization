"""Реализации интерфейсов конвейера на sherpa-onnx (CPU, без PyTorch)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from speech_pipeline.domain import Recognition, Span, SpeakerTurn, Token
from speech_pipeline.interfaces import Audio, Embedding

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Не найден нужный файл модели."""


def _pick(folder: Path, pattern: str) -> Path:
    """Возвращает файл по шаблону ``pattern`` в ``folder``, int8-версии в приоритете."""
    found = sorted(folder.glob(pattern), key=lambda p: ("int8" not in p.name, p.name))
    if not found:
        raise ModelNotFoundError(
            f"no {pattern} in {folder}; run scripts/download_models.py first"
        )
    return found[0]


DEFAULT_VAD = "silero_vad.onnx"
DEFAULT_EMBEDDING = "campplus_voxceleb.onnx"


def _named(folder: Path, name: str) -> Path:
    """Возвращает ``folder/name``, имя можно указать с ``.onnx`` или без."""
    for candidate in (folder / name, folder / f"{name}.onnx"):
        if candidate.is_file():
            return candidate
    raise ModelNotFoundError(f"model {name} not found in {folder}")


@dataclass(frozen=True, slots=True)
class ModelPaths:
    """Пути ко всем моделям.

    Attributes:
        vad: модель VAD (Silero или TEN VAD, различаются по имени файла).
        segmentation: модель сегментации pyannote.
        embedding: модель эмбеддингов голоса.
        asr_dir: папка ASR-модели, её тип описан в ``model.json``.
    """

    vad: Path
    segmentation: Path
    embedding: Path
    asr_dir: Path

    @classmethod
    def discover(
        cls,
        models_dir: Path,
        asr: str,
        vad: str = DEFAULT_VAD,
        embedding: str = DEFAULT_EMBEDDING,
    ) -> ModelPaths:
        """Находит модели в раскладке, которую создаёт ``scripts/download_models.py``.

        Args:
            models_dir: корневая папка моделей.
            asr: имя папки в ``models_dir/asr``.
            vad: имя файла в ``models_dir/vad``.
            embedding: имя файла в ``models_dir/embedding``.

        Raises:
            ModelNotFoundError: если какой-то модели нет.
        """
        asr_dir = models_dir / "asr" / asr
        if not asr_dir.is_dir():
            raise ModelNotFoundError(f"ASR model folder not found: {asr_dir}")
        return cls(
            vad=_named(models_dir / "vad", vad),
            segmentation=_pick(models_dir / "segmentation", "*.onnx"),
            embedding=_named(models_dir / "embedding", embedding),
            asr_dir=asr_dir,
        )


class SherpaVad:
    """Silero VAD или TEN VAD через sherpa-onnx (TEN, если это видно по имени файла)."""

    def __init__(
        self,
        model: Path,
        threshold: float = 0.5,
        min_silence: float = 0.4,
        min_speech: float = 0.25,
        max_speech: float = 20.0,
        num_threads: int = 1,
    ) -> None:
        self._config = sherpa_onnx.VadModelConfig()
        self.kind = "ten_vad" if "ten" in model.name.lower() else "silero_vad"
        model_config = getattr(self._config, self.kind)
        model_config.model = str(model)
        model_config.threshold = threshold
        model_config.min_silence_duration = min_silence
        model_config.min_speech_duration = min_speech
        model_config.max_speech_duration = max_speech
        self._window = int(model_config.window_size)
        self._config.num_threads = num_threads
        self._max_speech = max_speech

    def detect(self, samples: Audio, sample_rate: int) -> list[Span]:
        """Возвращает участки речи в секундах."""
        self._config.sample_rate = sample_rate
        vad = sherpa_onnx.VoiceActivityDetector(
            self._config, buffer_size_in_seconds=self._max_speech * 3
        )
        spans: list[Span] = []

        def drain() -> None:
            while not vad.empty():
                seg = vad.front
                spans.append(Span(seg.start / sample_rate,
                                  (seg.start + len(seg.samples)) / sample_rate))
                vad.pop()

        # sherpa-onnx VAD keeps only the last segment found inside one accept_waveform
        # call, so audio is fed window by window and drained after each window
        window = self._window
        block = window * 2000
        for offset in range(0, len(samples), block):
            piece = np.asarray(samples[offset:offset + block], dtype=np.float32)
            for start in range(0, len(piece), window):
                vad.accept_waveform(piece[start:start + window])
                if not vad.empty():
                    drain()
        vad.flush()
        drain()
        return spans


class SherpaDiarizer:
    """Сегментация pyannote + эмбеддинги + кластеризация через sherpa-onnx."""

    def __init__(
        self,
        segmentation: Path,
        embedding: Path,
        threshold: float = 1.0,
        num_threads: int = 1,
    ) -> None:
        self._segmentation = segmentation
        self._embedding = embedding
        self._threshold = threshold
        self._num_threads = num_threads
        self._num_clusters = -1
        self._sd = sherpa_onnx.OfflineSpeakerDiarization(self._make_config(-1))

    def _make_config(self, num_clusters: int) -> sherpa_onnx.OfflineSpeakerDiarizationConfig:
        segmentation, embedding = self._segmentation, self._embedding
        threshold, num_threads = self._threshold, self._num_threads
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation)
                ),
                num_threads=num_threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding), num_threads=num_threads
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters, threshold=threshold
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise ValueError("invalid diarization config, check model paths")
        return config

    def diarize(
        self, samples: Audio, sample_rate: int, num_speakers: int | None = None
    ) -> list[SpeakerTurn]:
        """Возвращает отрезки от начала чанка с локальными метками спикеров."""
        wanted = num_speakers if num_speakers is not None else -1
        if wanted != self._num_clusters:
            self._sd.set_config(self._make_config(wanted))
            self._num_clusters = wanted
        if sample_rate != self._sd.sample_rate:
            raise ValueError(f"diarizer expects {self._sd.sample_rate} Hz, got {sample_rate}")
        if len(samples) < sample_rate:
            return []
        result = self._sd.process(samples).sort_by_start_time()
        return [SpeakerTurn(r.start, r.end, r.speaker) for r in result]


class SherpaEmbedder:
    """Эмбеддинги голоса через sherpa-onnx."""

    MIN_SECONDS = 1.0

    def __init__(self, model: Path, num_threads: int = 1) -> None:
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=num_threads
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(self, samples: Audio, sample_rate: int) -> Embedding:
        """Возвращает эмбеддинг голоса; слишком короткий звук зацикливается до минимальной длины."""
        need = int(self.MIN_SECONDS * sample_rate)
        if 0 < len(samples) < need:
            samples = np.tile(samples, int(np.ceil(need / len(samples))))[:need]
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return np.zeros(self._extractor.dim, dtype=np.float32)
        return np.asarray(self._extractor.compute(stream), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class AsrSpec:
    """Как загружать папку ASR-модели.

    Attributes:
        kind: один из ``nemo_transducer``, ``transducer``, ``nemo_ctc``, ``sense_voice``,
            ``whisper``, ``qwen3_asr``.
        feature_dim: сколько fbank-признаков ждёт модель.
        language: язык для многоязычных моделей, которым его надо задать (Whisper).
    """

    kind: str
    feature_dim: int = 80
    language: str = ""

    @classmethod
    def load(cls, model_dir: Path) -> AsrSpec:
        """Читает ``model.json``, который пишет скрипт загрузки.

        Папка без него считается GigaAM-трансдьюсером, если в ней есть encoder,
        иначе SenseVoice.
        """
        spec_file = model_dir / "model.json"
        if spec_file.is_file():
            data = json.loads(spec_file.read_text(encoding="utf-8"))
            return cls(
                str(data["type"]),
                int(data.get("feature_dim", 80)),
                str(data.get("language", "")),
            )
        if list(model_dir.glob("encoder*.onnx")):
            return cls("nemo_transducer", 64)
        return cls("sense_voice")


def _transducer(model_dir: Path, spec: AsrSpec, num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(_pick(model_dir, "encoder*.onnx")),
        decoder=str(_pick(model_dir, "decoder*.onnx")),
        joiner=str(_pick(model_dir, "joiner*.onnx")),
        tokens=str(_pick(model_dir, "*tokens.txt")),
        num_threads=num_threads,
        feature_dim=spec.feature_dim,
        model_type=spec.kind,
        decoding_method="greedy_search",
    )


def _nemo_ctc(model_dir: Path, spec: AsrSpec, num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(_pick(model_dir, "model*.onnx")),
        tokens=str(_pick(model_dir, "*tokens.txt")),
        num_threads=num_threads,
        feature_dim=spec.feature_dim,
    )


def _sense_voice(
    model_dir: Path, spec: AsrSpec, num_threads: int
) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(_pick(model_dir, "model*.onnx")),
        tokens=str(_pick(model_dir, "*tokens.txt")),
        num_threads=num_threads,
        use_itn=True,
    )


def _whisper(model_dir: Path, spec: AsrSpec, num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(_pick(model_dir, "*encoder*.onnx")),
        decoder=str(_pick(model_dir, "*decoder*.onnx")),
        tokens=str(_pick(model_dir, "*tokens.txt")),
        language=spec.language,
        num_threads=num_threads,
        enable_token_timestamps=True,
    )


def _qwen3_asr(
    model_dir: Path, spec: AsrSpec, num_threads: int
) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(_pick(model_dir, "*conv*.onnx")),
        encoder=str(_pick(model_dir, "*encoder*.onnx")),
        decoder=str(_pick(model_dir, "*decoder*.onnx")),
        tokenizer=str(model_dir / "tokenizer"),
        num_threads=num_threads,
        feature_dim=spec.feature_dim,
    )


_Builder = Callable[[Path, AsrSpec, int], sherpa_onnx.OfflineRecognizer]
_BUILDERS: dict[str, _Builder] = {
    "nemo_transducer": _transducer,
    "transducer": _transducer,
    "nemo_ctc": _nemo_ctc,
    "sense_voice": _sense_voice,
    "whisper": _whisper,
    "qwen3_asr": _qwen3_asr,
}


class SherpaRecognizer:
    """Offline ASR через sherpa-onnx; семейство модели берётся из :class:`AsrSpec`."""

    def __init__(self, model_dir: Path, num_threads: int = 1) -> None:
        spec = AsrSpec.load(model_dir)
        builder = _BUILDERS.get(spec.kind)
        if builder is None:
            raise ValueError(f"unsupported ASR model type {spec.kind!r} in {model_dir}")
        self.kind = spec.kind
        self._recognizer = builder(model_dir, spec, num_threads)
        logger.info("ASR %s from %s", self.kind, model_dir.name)

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        """Распознаёт один сегмент; таймкоды токенов отдаёт, если модель их даёт."""
        if len(samples) < sample_rate // 10:
            return Recognition("")
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._recognizer.decode_stream(stream)
        result = stream.result
        stamps = list(result.timestamps or [])
        if len(stamps) != len(result.tokens):
            return Recognition(result.text.strip())
        tokens = tuple(Token(t, float(s)) for t, s in zip(result.tokens, stamps, strict=True))
        return Recognition(result.text.strip(), tokens)


@dataclass(frozen=True, slots=True)
class SherpaModels:
    """Все компоненты sherpa-onnx, нужные конвейеру."""

    vad: SherpaVad
    diarizer: SherpaDiarizer
    embedder: SherpaEmbedder
    recognizer: SherpaRecognizer


def load_models(
    paths: ModelPaths,
    num_threads: int = 4,
    cluster_threshold: float = 1.0,
) -> SherpaModels:
    """Загружает все модели.

    Args:
        paths: пути к моделям.
        num_threads: потоков ONNX Runtime на модель.
        cluster_threshold: порог кластеризации в диаризации (больше значит меньше спикеров).

    Returns:
        Загруженные модели.
    """
    return SherpaModels(
        vad=SherpaVad(paths.vad),
        diarizer=SherpaDiarizer(paths.segmentation, paths.embedding,
                                cluster_threshold, num_threads),
        embedder=SherpaEmbedder(paths.embedding, num_threads),
        recognizer=SherpaRecognizer(paths.asr_dir, num_threads),
    )
