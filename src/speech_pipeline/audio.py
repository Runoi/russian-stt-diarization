"""Декодирование звука через ffmpeg в float32 с доступом через memmap.

Записи бывают многочасовыми: сутки звука 16 кГц в float32 занимают около 5,5 ГБ.
Поэтому звук пишется во временный файл и открывается как memmap: в память
подгружаются только те части, которые сейчас обрабатываются.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import TracebackType

import numpy as np

from speech_pipeline.interfaces import Audio

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


class AudioDecodeError(RuntimeError):
    """ffmpeg не найден или не смог декодировать файл."""


class DecodedAudio:
    """Декодирует файл через ffmpeg и отдаёт звук только для чтения (memmap).

    Используется как контекстный менеджер, временный файл удаляется на выходе.

    Example:
        >>> with DecodedAudio(Path("talk.m4a")) as audio:  # doctest: +SKIP
        ...     print(audio.duration)
    """

    def __init__(
        self,
        path: Path,
        sample_rate: int = SAMPLE_RATE,
        ffmpeg: str = "ffmpeg",
    ) -> None:
        self.path = path
        self.sample_rate = sample_rate
        self._ffmpeg = ffmpeg
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._samples: Audio | None = None

    @property
    def samples(self) -> Audio:
        """Моно-сигнал float32 в диапазоне [-1, 1].

        Raises:
            RuntimeError: если обратиться вне блока ``with``.
        """
        if self._samples is None:
            raise RuntimeError("DecodedAudio is not open")
        return self._samples

    @property
    def duration(self) -> float:
        """Длина в секундах."""
        return len(self.samples) / self.sample_rate

    def __enter__(self) -> DecodedAudio:
        if not self.path.is_file():
            raise AudioDecodeError(f"file not found: {self.path}")
        if shutil.which(self._ffmpeg) is None:
            raise AudioDecodeError(f"ffmpeg executable not found: {self._ffmpeg}")

        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="speech-pipeline-", ignore_cleanup_errors=True
        )
        raw = Path(self._tmpdir.name) / "audio.f32"
        cmd = [
            self._ffmpeg, "-nostdin", "-hide_banner", "-v", "error",
            "-i", str(self.path),
            "-ac", "1", "-ar", str(self.sample_rate), "-f", "f32le", str(raw),
        ]
        logger.info("decoding %s", self.path.name)
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            self._cleanup()
            raise AudioDecodeError(exc.stderr.strip() or "ffmpeg failed") from exc

        if raw.stat().st_size == 0:
            self._samples = np.zeros(0, dtype=np.float32)
        else:
            self._samples = np.memmap(raw, dtype=np.float32, mode="r")
        logger.info("decoded %.1f s of audio", self.duration)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._cleanup()

    def _cleanup(self) -> None:
        samples, self._samples = self._samples, None
        mmap = getattr(samples, "_mmap", None)
        if mmap is not None:
            # Windows cannot delete a file that is still mapped
            mmap.close()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
