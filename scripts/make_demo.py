"""Генерирует синтетический русский диалог нескольких голосов с точной разметкой.

Голоса — открытые модели Piper TTS (через sherpa-onnx), поэтому в демо нет голоса
реального человека. На выходе WAV 16 кГц и JSON-эталон с отрезками спикеров
и текстами для ``scripts/evaluate.py``.

Usage:
    python scripts/make_demo.py --minutes 30 --out demo/dialogue
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from download_models import RELEASES, ModelAsset, fetch
from scipy.signal import resample_poly

logger = logging.getLogger("make_demo")

VOICES = ["denis", "irina", "dmitri", "ruslan"]
SAMPLE_RATE = 16_000
PHRASES = Path(__file__).with_name("demo_phrases.txt")


def load_voice(models_dir: Path, voice: str, threads: int) -> sherpa_onnx.OfflineTts:
    """Скачивает (если нужно) и загружает один голос Piper."""
    name = f"vits-piper-ru_RU-{voice}-medium-int8"
    folder = fetch(
        ModelAsset(name, f"{RELEASES}/tts-models/{name}.tar.bz2", f"tts/{voice}", "MIT"),
        models_dir,
    )
    model = next(p for p in folder.glob("*.onnx"))
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model),
                tokens=str(folder / "tokens.txt"),
                data_dir=str(folder / "espeak-ng-data"),
            ),
            num_threads=threads,
        ),
    )
    return sherpa_onnx.OfflineTts(config)


def synthesize(tts: sherpa_onnx.OfflineTts, text: str, speed: float) -> np.ndarray:
    """Синтезирует текст и пересэмплирует в 16 кГц."""
    audio = tts.generate(text, sid=0, speed=speed)
    samples = np.asarray(audio.samples, dtype=np.float32)
    if audio.sample_rate != SAMPLE_RATE:
        gcd = np.gcd(audio.sample_rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // gcd, audio.sample_rate // gcd)
    return samples.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--speakers", type=int, default=3, choices=range(2, len(VOICES) + 1))
    parser.add_argument("--out", type=Path, default=Path("demo/dialogue"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rng = random.Random(args.seed)
    phrases = [p.strip() for p in PHRASES.read_text(encoding="utf-8").splitlines() if p.strip()]
    voices = [load_voice(args.models_dir, v, args.threads) for v in VOICES[: args.speakers]]

    pieces: list[np.ndarray] = []
    turns: list[dict[str, object]] = []
    cursor, target, speaker = 0.0, args.minutes * 60.0, 0
    while cursor < target:
        # several sentences per turn, sometimes the same speaker continues after a pause
        text = " ".join(rng.sample(phrases, rng.randint(1, 3)))
        samples = synthesize(voices[speaker], text, speed=rng.uniform(0.9, 1.1))
        duration = len(samples) / SAMPLE_RATE
        turns.append({"speaker": speaker, "start": round(cursor, 3),
                      "end": round(cursor + duration, 3), "text": text})
        pause = rng.uniform(0.3, 1.5)
        pieces += [samples, np.zeros(int(pause * SAMPLE_RATE), dtype=np.float32)]
        cursor += duration + pause
        if rng.random() < 0.85:
            speaker = rng.choice([s for s in range(args.speakers) if s != speaker])
        if len(turns) % 50 == 0:
            logger.info("%.1f / %.1f min", cursor / 60, args.minutes)

    audio = np.concatenate(pieces)
    peak = float(np.abs(audio).max()) or 1.0
    pcm = (audio / peak * 0.9 * 32767).astype(np.int16)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wav_path = args.out.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    ref_path = args.out.with_suffix(".reference.json")
    ref_path.write_text(
        json.dumps({"duration": round(cursor, 3), "turns": turns}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    logger.info("wrote %s (%.1f min, %d turns) and %s", wav_path, cursor / 60, len(turns), ref_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
