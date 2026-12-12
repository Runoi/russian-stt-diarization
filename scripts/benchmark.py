"""Сравнение моделей и настроек на наборе записей.

Каждый прогон — это базовая конфигурация, у которой переопределены часть настроек.
Список в переопределении раскрывается в прогон на каждое значение (декартово
произведение по спискам), так модель эмбеддингов можно перебрать вместе с порогом
кластеризации.

Usage:
    python scripts/benchmark.py bench.json -o bench-out

Манифест (пути считаются от папки манифеста)::

    {
      "baseline": {"asr": "giga-am-v4", "vad": "silero_vad.onnx",
                   "embedding": "campplus_voxceleb.onnx", "cluster_threshold": 1.0},
      "runs": [
        {"asr": ["giga-am-v3", "zipformer-ru"]},
        {"embedding": ["titanet_small.onnx"], "cluster_threshold": [0.8, 1.0, 1.2]}
      ],
      "items": [
        {"name": "demo", "audio": "demo/dialogue.wav",
         "reference": "demo/dialogue.reference.json", "chunk_minutes": 5},
        {"name": "poem", "audio": "poem.m4a", "reference": "poem.txt"}
      ]
    }

Эталон ``.json`` — формат ``make_demo.py`` (текст и отрезки спикеров), эталон ``.txt``
содержит только текст. Для записей без эталона всё равно считаются число спикеров,
доля слов латиницей и RTF.

Результаты ASR кешируются по (модель ASR, модель VAD, звук сегмента), поэтому прогоны,
где меняется только диаризация, не запускают распознавание заново. Их RTF всё равно
включает время ASR, замеренное при первом расчёте.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from speech_pipeline.audio import AudioDecodeError, DecodedAudio
from speech_pipeline.backends.sherpa import (
    ModelNotFoundError,
    ModelPaths,
    SherpaDiarizer,
    SherpaEmbedder,
    SherpaRecognizer,
    SherpaVad,
)
from speech_pipeline.chunking import ChunkingConfig
from speech_pipeline.domain import Recognition, Span, SpeakerTurn, Transcript
from speech_pipeline.interfaces import Audio, Embedding
from speech_pipeline.metrics import latin_word_ratio, speaker_error_rate, word_error_rate
from speech_pipeline.output import to_text
from speech_pipeline.pipeline import PipelineConfig, TranscriptionPipeline

logger = logging.getLogger("benchmark")

SETTINGS = ("asr", "vad", "embedding", "cluster_threshold")


@dataclass
class Stopwatch:
    """Сколько секунд ушло на каждый этап конвейера."""

    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    @property
    def total(self) -> float:
        return sum(self.seconds.values())


class TimedVad:
    """Обёртка над VAD, которая замеряет время работы."""

    def __init__(self, inner: SherpaVad, watch: Stopwatch) -> None:
        self._inner, self._watch = inner, watch

    def detect(self, samples: Audio, sample_rate: int) -> list[Span]:
        started = time.perf_counter()
        try:
            return self._inner.detect(samples, sample_rate)
        finally:
            self._watch.seconds["vad"] += time.perf_counter() - started


class TimedDiarizer:
    """Обёртка над диаризатором, которая замеряет время работы."""

    def __init__(self, inner: SherpaDiarizer, watch: Stopwatch) -> None:
        self._inner, self._watch = inner, watch

    def diarize(
        self, samples: Audio, sample_rate: int, num_speakers: int | None = None
    ) -> list[SpeakerTurn]:
        started = time.perf_counter()
        try:
            return self._inner.diarize(samples, sample_rate, num_speakers)
        finally:
            self._watch.seconds["diarization"] += time.perf_counter() - started


class TimedEmbedder:
    """Обёртка над моделью эмбеддингов, которая замеряет время работы."""

    def __init__(self, inner: SherpaEmbedder, watch: Stopwatch) -> None:
        self._inner, self._watch = inner, watch

    def embed(self, samples: Audio, sample_rate: int) -> Embedding:
        started = time.perf_counter()
        try:
            return self._inner.embed(samples, sample_rate)
        finally:
            self._watch.seconds["embedding"] += time.perf_counter() - started


class CachedRecognizer:
    """Обёртка над ASR, которая кеширует результат по звуку сегмента.

    Попадание в кеш стоит столько же, сколько исходный вызов, чтобы RTF был
    сравним между прогонами.
    """

    def __init__(
        self,
        inner: SherpaRecognizer,
        cache: dict[str, tuple[Recognition, float]],
        watch: Stopwatch,
    ) -> None:
        self._inner, self._cache, self._watch = inner, cache, watch

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        key = hashlib.sha1(samples.tobytes(), usedforsecurity=False).hexdigest()
        if key not in self._cache:
            started = time.perf_counter()
            result = self._inner.transcribe(samples, sample_rate)
            self._cache[key] = (result, time.perf_counter() - started)
        result, seconds = self._cache[key]
        self._watch.seconds["asr"] += seconds
        return result


@dataclass(frozen=True)
class Item:
    """Одна запись из набора."""

    name: str
    audio: Path
    reference: Path | None = None
    chunk_minutes: float = 10.0
    num_speakers: int | None = None


@dataclass(frozen=True)
class Reference:
    """Эталон: текст и, если известны, отрезки спикеров."""

    text: str
    turns: list[SpeakerTurn] | None = None

    @classmethod
    def load(cls, path: Path) -> Reference:
        if path.suffix == ".txt":
            return cls(path.read_text(encoding="utf-8"))
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(" ".join(t["text"] for t in data["turns"]), _turns(data["turns"]))


def _turns(items: list[dict[str, Any]]) -> list[SpeakerTurn]:
    labels: dict[str, int] = {}
    return [
        SpeakerTurn(float(i["start"]), float(i["end"]),
                    labels.setdefault(str(i["speaker"]), len(labels)))
        for i in items
    ]


def expand_runs(baseline: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Возвращает базовую конфигурацию и все раскрытые переопределения без повторов.

    Args:
        baseline: настройки базовой конфигурации.
        runs: переопределения; списки раскрываются в прогон на каждое значение.

    Returns:
        Полные настройки каждого прогона; имя прогона лежит в ``"name"``.

    Raises:
        ValueError: если в переопределении неизвестная настройка.
    """
    result = [{**baseline, "name": "baseline"}]
    seen = {tuple(baseline[k] for k in SETTINGS)}
    for override in runs:
        unknown = set(override) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings in run: {sorted(unknown)}")
        keys = list(override)
        values = [v if isinstance(v, list) else [v] for v in override.values()]
        for combo in itertools.product(*values):
            settings = {**baseline, **dict(zip(keys, combo, strict=True))}
            signature = tuple(settings[k] for k in SETTINGS)
            if signature in seen:
                continue
            seen.add(signature)
            name = ",".join(f"{k}={v}" for k, v in zip(keys, combo, strict=True))
            result.append({**settings, "name": name})
    return result


class ModelCache:
    """Загружает каждую модель один раз и отдаёт её всем прогонам."""

    def __init__(self, models_dir: Path, threads: int) -> None:
        self._dir, self._threads = models_dir, threads
        self._loaded: dict[tuple[Any, ...], Any] = {}
        self.asr_results: dict[tuple[str, str], dict[str, tuple[Recognition, float]]] = (
            defaultdict(dict)
        )

    def _get(self, key: tuple[Any, ...], factory: Callable[[], Any]) -> Any:
        if key not in self._loaded:
            self._loaded[key] = factory()
        return self._loaded[key]

    def pipeline(
        self, settings: dict[str, Any], config: PipelineConfig, watch: Stopwatch
    ) -> TranscriptionPipeline:
        paths = ModelPaths.discover(
            self._dir, settings["asr"], settings["vad"], settings["embedding"]
        )
        vad = self._get(("vad", paths.vad), lambda: SherpaVad(paths.vad))
        diarizer = self._get(
            ("diar", paths.embedding, settings["cluster_threshold"]),
            lambda: SherpaDiarizer(paths.segmentation, paths.embedding,
                                   float(settings["cluster_threshold"]), self._threads),
        )
        embedder = self._get(("emb", paths.embedding),
                             lambda: SherpaEmbedder(paths.embedding, self._threads))
        recognizer = self._get(("asr", paths.asr_dir),
                               lambda: SherpaRecognizer(paths.asr_dir, self._threads))
        cache = self.asr_results[(settings["asr"], settings["vad"])]
        return TranscriptionPipeline(
            TimedVad(vad, watch),
            TimedDiarizer(diarizer, watch),
            TimedEmbedder(embedder, watch),
            CachedRecognizer(recognizer, cache, watch),
            config,
        )


def score(item: Item, transcript: Transcript, seconds: float) -> dict[str, Any]:
    """Считает метрики одного результата."""
    text = " ".join(u.text for u in transcript.utterances)
    row: dict[str, Any] = {
        "speakers": len(transcript.speakers),
        "latin_pct": round(latin_word_ratio(text) * 100, 2),
        "rtf": round(seconds / transcript.duration, 3) if transcript.duration else 0.0,
        "wer_pct": "",
        "speaker_error_pct": "",
        "ref_speakers": item.num_speakers or "",
    }
    if item.reference is not None:
        reference = Reference.load(item.reference)
        row["wer_pct"] = round(word_error_rate(reference.text, text) * 100, 2)
        if reference.turns is not None:
            hyp = [SpeakerTurn(u.start, u.end, u.speaker) for u in transcript.utterances]
            row["speaker_error_pct"] = round(speaker_error_rate(reference.turns, hyp) * 100, 2)
            row["ref_speakers"] = len({t.speaker for t in reference.turns})
    return row


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], list[Item]]:
    """Читает манифест, пути считает от его папки."""
    data = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    items = [
        Item(
            name=str(i["name"]),
            audio=base / i["audio"],
            reference=base / i["reference"] if i.get("reference") else None,
            chunk_minutes=float(i.get("chunk_minutes", 10.0)),
            num_speakers=i.get("num_speakers"),
        )
        for i in data["items"]
    ]
    return expand_runs(data["baseline"], data.get("runs", [])), items


COLUMNS = ["run", "item", "speakers", "ref_speakers", "wer_pct", "speaker_error_pct",
           "latin_pct", "rtf"]


def write_report(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Пишет результаты в CSV и в таблицу Markdown."""
    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(r[c]) for c in COLUMNS) + " |" for r in rows]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("bench-out"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("speech_pipeline").setLevel(logging.WARNING)

    try:
        runs, items = load_manifest(args.manifest)
    except (OSError, KeyError, ValueError) as exc:
        logger.error("bad manifest: %s", exc)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = ModelCache(args.models_dir, args.threads)

    rows: list[dict[str, Any]] = []
    for run in runs:
        for item in items:
            watch = Stopwatch()
            chunk_seconds = item.chunk_minutes * 60.0
            config = PipelineConfig(
                chunking=ChunkingConfig(chunk_seconds=chunk_seconds,
                                        search_seconds=min(90.0, chunk_seconds / 4)),
                num_speakers=item.num_speakers,
            )
            try:
                pipeline = models.pipeline(run, config, watch)
                with DecodedAudio(item.audio) as audio:
                    transcript = pipeline.run(audio.samples, audio.sample_rate)
            except (ModelNotFoundError, AudioDecodeError, ValueError) as exc:
                logger.error("%s / %s: %s", run["name"], item.name, exc)
                continue
            row = {"run": run["name"], "item": item.name,
                   **score(item, transcript, watch.total)}
            rows.append(row)
            logger.info("%s / %s: %s", run["name"], item.name,
                        {k: row[k] for k in COLUMNS[2:]})
            run_dir = args.out_dir / "transcripts" / run["name"].replace("=", "-")
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / f"{item.name}.txt").write_text(to_text(transcript), encoding="utf-8")
        write_report(rows, args.out_dir)
    logger.info("report: %s", args.out_dir / "results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
