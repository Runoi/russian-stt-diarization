"""Тесты декодирования через ffmpeg и записи результатов."""

import shutil
import subprocess
from pathlib import Path

import pytest

from speech_pipeline.audio import AudioDecodeError, DecodedAudio
from speech_pipeline.domain import Transcript, Utterance
from speech_pipeline.output import write_outputs

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_decoded_audio_resamples_to_mono_16k(tmp_path: Path) -> None:
    source = tmp_path / "tone.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-ac", "2", "-ar", "44100", str(source)],
        check=True,
    )
    with DecodedAudio(source) as audio:
        assert audio.sample_rate == 16_000
        assert audio.duration == pytest.approx(2.0, abs=0.1)
        assert 0.1 < float(abs(audio.samples).max()) <= 1.0
    with pytest.raises(RuntimeError, match="not open"):
        _ = audio.samples


@needs_ffmpeg
def test_decoded_audio_rejects_garbage(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(AudioDecodeError), DecodedAudio(bad):
        pass


def test_decoded_audio_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AudioDecodeError, match="not found"), DecodedAudio(tmp_path / "x.wav"):
        pass


def test_write_outputs_all_formats(tmp_path: Path) -> None:
    transcript = Transcript(5.0, [Utterance(0, 0.0, 1.5, "hello"), Utterance(1, 2.0, 3.0, "hi")])
    paths = write_outputs(transcript, tmp_path / "out", "talk", ["json", "txt", "srt"])
    assert [p.name for p in paths] == ["talk.json", "talk.txt", "talk.srt"]
    assert "Speaker 2: hi" in (tmp_path / "out" / "talk.txt").read_text(encoding="utf-8")


def test_write_outputs_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="docx"):
        write_outputs(Transcript(1.0), tmp_path, "x", ["docx"])
