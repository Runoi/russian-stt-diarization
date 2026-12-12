"""Тесты скрипта сравнения моделей и описания ASR-модели."""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from speech_pipeline.backends.sherpa import AsrSpec
from speech_pipeline.domain import Recognition, Transcript, Utterance
from speech_pipeline.interfaces import Audio

ROOT = Path(__file__).resolve().parents[1]
BASELINE = {"asr": "a", "vad": "v", "embedding": "e", "cluster_threshold": 1.0}


@functools.cache
def _benchmark() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while the class is created
    sys.modules["benchmark"] = module
    spec.loader.exec_module(module)
    return module


def test_expand_runs_cartesian_product() -> None:
    """Списки раскрываются в прогон на каждую комбинацию, после базового."""
    runs = _benchmark().expand_runs(
        BASELINE, [{"embedding": ["x", "y"], "cluster_threshold": [0.8, 1.2]}]
    )
    assert [r["name"] for r in runs] == [
        "baseline",
        "embedding=x,cluster_threshold=0.8",
        "embedding=x,cluster_threshold=1.2",
        "embedding=y,cluster_threshold=0.8",
        "embedding=y,cluster_threshold=1.2",
    ]
    assert runs[1]["asr"] == "a", "unchanged settings come from the baseline"


def test_expand_runs_skips_duplicates_of_baseline() -> None:
    """Переопределение, совпадающее с базовым, не запускается второй раз."""
    runs = _benchmark().expand_runs(BASELINE, [{"asr": ["a", "b"]}, {"asr": "b"}])
    assert [r["name"] for r in runs] == ["baseline", "asr=b"]


def test_expand_runs_rejects_unknown_setting() -> None:
    """Опечатка в манифесте не игнорируется молча, а сообщается."""
    with pytest.raises(ValueError, match="unknown settings"):
        _benchmark().expand_runs(BASELINE, [{"asrr": "b"}])


def test_asr_spec_reads_model_json(tmp_path: Path) -> None:
    """Семейство модели определяет model.json от скрипта загрузки."""
    (tmp_path / "model.json").write_text(json.dumps({"type": "nemo_ctc", "feature_dim": 64}))
    assert AsrSpec.load(tmp_path) == AsrSpec("nemo_ctc", 64)


def test_asr_spec_legacy_folder_with_encoder_is_gigaam(tmp_path: Path) -> None:
    """Папки, скачанные до появления model.json, продолжают работать."""
    (tmp_path / "encoder.int8.onnx").touch()
    assert AsrSpec.load(tmp_path) == AsrSpec("nemo_transducer", 64)


def _transcript(*utterances: Utterance) -> Transcript:
    return Transcript(duration=4.0, utterances=tuple(utterances))


TWO_VOICES = _transcript(
    Utterance(5, 0.0, 2.0, "Привет, мир."),
    Utterance(7, 2.0, 4.0, "Как дела?"),
)


def _json_reference(tmp_path: Path) -> Path:
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({"duration": 4.0, "turns": [
        {"speaker": "anna", "start": 0.0, "end": 2.0, "text": "привет мир"},
        {"speaker": "boris", "start": 2.0, "end": 4.0, "text": "как дела"},
    ]}), encoding="utf-8")
    return path


def test_score_json_reference_perfect_match(tmp_path: Path) -> None:
    """Те же слова и границы спикеров под другими метками дают нулевые ошибки."""
    bench = _benchmark()
    item = bench.Item("x", Path("x.wav"), reference=_json_reference(tmp_path))
    row = bench.score(item, TWO_VOICES, seconds=1.0)
    assert row["wer_pct"] == 0.0
    assert row["speaker_error_pct"] == 0.0
    assert (row["speakers"], row["ref_speakers"]) == (2, 2)
    assert row["rtf"] == 0.25, "1 s of work for 4 s of audio"


def test_score_json_reference_merged_speakers(tmp_path: Path) -> None:
    """Одна метка на два голоса ошибочна для половины времени речи."""
    bench = _benchmark()
    item = bench.Item("x", Path("x.wav"), reference=_json_reference(tmp_path))
    merged = _transcript(Utterance(0, 0.0, 4.0, "Привет, мир. Как дела?"))
    row = bench.score(item, merged, seconds=1.0)
    assert row["speaker_error_pct"] == 50.0
    assert row["speakers"] == 1


def test_score_text_reference_has_wer_only(tmp_path: Path) -> None:
    """Эталон .txt даёт только WER, метрики спикеров пустые."""
    bench = _benchmark()
    ref = tmp_path / "ref.txt"
    ref.write_text("привет мир как твои дела", encoding="utf-8")
    row = bench.score(bench.Item("x", Path("x.wav"), reference=ref), TWO_VOICES, 1.0)
    assert row["wer_pct"] == 20.0, "one deleted word out of five"
    assert row["speaker_error_pct"] == ""


def test_score_without_reference_reports_latin_share() -> None:
    """Без эталона заполняются только метрики, которым он не нужен."""
    bench = _benchmark()
    noisy = _transcript(Utterance(0, 0.0, 4.0, "Да, okay, пошли домой"))
    row = bench.score(bench.Item("x", Path("x.wav"), num_speakers=3), noisy, 1.0)
    assert row["wer_pct"] == ""
    assert row["latin_pct"] == 25.0
    assert row["ref_speakers"] == 3, "known speaker count is shown for comparison"


def test_score_counts_distinct_reference_speakers(tmp_path: Path) -> None:
    """Спикер с несколькими отрезками считается одним."""
    bench = _benchmark()
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"duration": 4.0, "turns": [
        {"speaker": "anna", "start": 0.0, "end": 1.0, "text": "привет"},
        {"speaker": "boris", "start": 1.0, "end": 3.0, "text": "мир как"},
        {"speaker": "anna", "start": 3.0, "end": 4.0, "text": "дела"},
    ]}), encoding="utf-8")
    row = bench.score(bench.Item("x", Path("x.wav"), reference=ref), TWO_VOICES, 1.0)
    assert row["ref_speakers"] == 2


class CountingRecognizer:
    """Заглушка ASR: текст — средняя амплитуда, каждый вызов считается."""

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, samples: Audio, sample_rate: int) -> Recognition:
        self.calls += 1
        return Recognition(f"{float(np.mean(samples)):.1f}")


def _cached(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, CountingRecognizer, Any]:
    """Кеширующий ASR, у которого каждый вызов модели занимает ровно 2 с поддельного времени."""
    bench = _benchmark()
    ticks = iter(range(0, 1000, 2))
    monkeypatch.setattr(bench.time, "perf_counter", lambda: float(next(ticks)))
    inner, watch = CountingRecognizer(), bench.Stopwatch()
    return bench.CachedRecognizer(inner, {}, watch), inner, watch


def test_cached_recognizer_reuses_result_for_same_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Один и тот же сегмент распознаётся один раз, второй вызов берёт результат из кеша."""
    cached, inner, _ = _cached(monkeypatch)
    segment = np.full(160, 0.5, dtype=np.float32)
    first = cached.transcribe(segment, 16000)
    second = cached.transcribe(segment.copy(), 16000)
    assert (first.text, second.text) == ("0.5", "0.5")
    assert inner.calls == 1


def test_cached_recognizer_different_audio_is_recognized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Разные сегменты кеш не путает."""
    cached, inner, _ = _cached(monkeypatch)
    a = cached.transcribe(np.full(160, 0.5, dtype=np.float32), 16000)
    b = cached.transcribe(np.full(160, 0.25, dtype=np.float32), 16000)
    assert (a.text, b.text) == ("0.5", "0.2")
    assert inner.calls == 2


def test_cached_recognizer_charges_original_time_on_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Попадание в кеш стоит столько же, сколько исходный вызов, чтобы RTF был сравним."""
    cached, _, watch = _cached(monkeypatch)
    segment = np.full(160, 0.5, dtype=np.float32)
    cached.transcribe(segment, 16000)
    cached.transcribe(segment, 16000)
    assert watch.seconds["asr"] == 4.0, "two calls of 2 s each, one of them from cache"


def test_load_manifest_resolves_paths_and_defaults(tmp_path: Path) -> None:
    """Относительные пути считаются от папки манифеста, абсолютные не меняются."""
    bench = _benchmark()
    absolute = tmp_path / "elsewhere" / "b.wav"
    manifest = tmp_path / "sets" / "bench.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({
        "baseline": BASELINE,
        "runs": [{"asr": "z"}],
        "items": [
            {"name": "a", "audio": "audio/a.wav", "reference": "a.txt",
             "chunk_minutes": 5, "num_speakers": 2},
            {"name": "b", "audio": str(absolute)},
        ],
    }), encoding="utf-8")
    runs, items = bench.load_manifest(manifest)
    assert [r["name"] for r in runs] == ["baseline", "asr=z"]
    first, second = items
    assert first.audio == manifest.parent / "audio" / "a.wav"
    assert first.reference == manifest.parent / "a.txt"
    assert (first.chunk_minutes, first.num_speakers) == (5.0, 2)
    assert second.audio == absolute
    assert (second.reference, second.chunk_minutes, second.num_speakers) == (None, 10.0, None)


def test_write_report_csv_and_markdown(tmp_path: Path) -> None:
    """Прогоны идут по порядку с фиксированными колонками, пустые метрики остаются пустыми."""
    rows = [
        {"run": "baseline", "item": "demo", "speakers": 3, "ref_speakers": 3, "wer_pct": 1.21,
         "speaker_error_pct": 8.71, "latin_pct": 0.1, "rtf": 0.15, "extra": "ignored"},
        {"run": "asr=x", "item": "talk", "speakers": 2, "ref_speakers": "", "wer_pct": "",
         "speaker_error_pct": "", "latin_pct": 0.0, "rtf": 0.2},
    ]
    _benchmark().write_report(rows, tmp_path)
    assert (tmp_path / "results.csv").read_text(encoding="utf-8").splitlines() == [
        "run,item,speakers,ref_speakers,wer_pct,speaker_error_pct,latin_pct,rtf",
        "baseline,demo,3,3,1.21,8.71,0.1,0.15",
        "asr=x,talk,2,,,,0.0,0.2",
    ]
    assert (tmp_path / "results.md").read_text(encoding="utf-8").splitlines() == [
        "| run | item | speakers | ref_speakers | wer_pct | speaker_error_pct | latin_pct | rtf |",
        "|---|---|---|---|---|---|---|---|",
        "| baseline | demo | 3 | 3 | 1.21 | 8.71 | 0.1 | 0.15 |",
        "| asr=x | talk | 2 |  |  |  | 0.0 | 0.2 |",
    ]
