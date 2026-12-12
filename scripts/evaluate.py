"""Сравнивает JSON-результат конвейера с эталоном от make_demo.py.

Usage:
    python scripts/evaluate.py demo/dialogue.reference.json output/dialogue.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from speech_pipeline.domain import SpeakerTurn
from speech_pipeline.metrics import speaker_error_rate, word_error_rate

logger = logging.getLogger("evaluate")


def _turns(items: list[dict[str, Any]]) -> list[SpeakerTurn]:
    labels: dict[str, int] = {}
    return [
        SpeakerTurn(float(i["start"]), float(i["end"]),
                    labels.setdefault(str(i["speaker"]), len(labels)))
        for i in items
    ]


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("hypothesis", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    hyp = json.loads(args.hypothesis.read_text(encoding="utf-8"))
    ref_turns, hyp_turns = ref["turns"], hyp["utterances"]

    wer = word_error_rate(" ".join(t["text"] for t in ref_turns),
                          " ".join(u["text"] for u in hyp_turns))
    ser = speaker_error_rate(_turns(ref_turns), _turns(hyp_turns))
    logger.info("duration        %.1f min", ref["duration"] / 60)
    logger.info("chunks          %d", hyp.get("num_chunks", 1))
    logger.info("speakers        ref %d / hyp %d",
                len({t["speaker"] for t in ref_turns}), len(hyp["speakers"]))
    logger.info("WER             %.2f %%", wer * 100)
    logger.info("speaker error   %.2f %%", ser * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
