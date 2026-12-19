"""Командная строка: ``speech-pipeline <audio> [options]``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from speech_pipeline.audio import AudioDecodeError, DecodedAudio
from speech_pipeline.chunking import ChunkingConfig
from speech_pipeline.output import WRITERS, write_outputs
from speech_pipeline.pipeline import PipelineConfig, TranscriptionPipeline
from speech_pipeline.stitching import StitchingConfig

logger = logging.getLogger("speech_pipeline")


def build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов."""
    parser = argparse.ArgumentParser(
        prog="speech-pipeline",
        description="Transcribe a recording of any length with speaker labels (CPU).",
    )
    parser.add_argument("audio", type=Path, nargs="+", help="input files (anything ffmpeg reads)")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("output"))
    parser.add_argument("-f", "--formats", default="txt,json,srt",
                        help=f"comma-separated: {','.join(WRITERS)}")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--asr", default="giga-am-v3", help="folder name under models/asr")
    parser.add_argument("--vad", default="silero_vad.onnx", help="file name under models/vad")
    parser.add_argument("--embedding", default="campplus_voxceleb.onnx",
                        help="file name under models/embedding")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-minutes", type=float, default=10.0,
                        help="diarize long files in chunks of about this length")
    parser.add_argument("--overlap-seconds", type=float, default=20.0)
    parser.add_argument("--cluster-threshold", type=float, default=1.0,
                        help="diarization clustering threshold inside a chunk")
    parser.add_argument("--match-threshold", type=float, default=0.5,
                        help="cosine similarity to reuse a speaker across chunks")
    parser.add_argument("-n", "--num-speakers", type=int, default=None,
                        help="known number of speakers (upper bound for long files)")
    parser.add_argument("--no-phrase-smoothing", action="store_true",
                        help="assign speakers per word instead of per phrase")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI. Возвращает код выхода."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    chunk_seconds = args.chunk_minutes * 60.0
    try:
        config = PipelineConfig(
            chunking=ChunkingConfig(
                chunk_seconds=chunk_seconds,
                overlap_seconds=args.overlap_seconds,
                search_seconds=min(90.0, chunk_seconds / 4),
            ),
            stitching=StitchingConfig(similarity_threshold=args.match_threshold),
            num_speakers=args.num_speakers,
            phrase_smoothing=not args.no_phrase_smoothing,
        )
    except ValueError as exc:
        logger.error("invalid options: %s", exc)
        return 2
    # heavy import after argument parsing keeps --help fast
    from speech_pipeline.backends.sherpa import ModelNotFoundError, ModelPaths, load_models

    try:
        models = load_models(
            ModelPaths.discover(args.models_dir, args.asr, args.vad, args.embedding),
            num_threads=args.threads,
            cluster_threshold=args.cluster_threshold,
        )
    except (ModelNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    pipeline = TranscriptionPipeline(
        models.vad, models.diarizer, models.embedder, models.recognizer, config
    )

    failed = 0
    for path in args.audio:
        try:
            with DecodedAudio(path) as audio:
                transcript = pipeline.run(
                    audio.samples, audio.sample_rate,
                    progress=lambda done, total: logger.info("chunk %d/%d", done, total),
                )
            for written in write_outputs(transcript, args.out_dir, path.stem, formats):
                logger.info("wrote %s", written)
        except (AudioDecodeError, ValueError) as exc:
            logger.error("%s: %s", path, exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
