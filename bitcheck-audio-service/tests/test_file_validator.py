import io
import struct
import wave
from pathlib import Path

import pytest

from app.services.file_validator import validate_upload


def _make_wav_bytes(duration_ms: int = 500, sample_rate: int = 22050) -> bytes:
    """Generate a minimal valid WAV file in memory."""
    buf = io.BytesIO()
    num_samples = int(sample_rate * duration_ms / 1000)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * num_samples * 2)
    return buf.getvalue()


def test_supported_wav_passes():
    content = _make_wav_bytes()
    result = validate_upload(content, "test.wav")
    assert result.valid is True
    assert result.extension == ".wav"
    assert len(result.sha256) == 64
    assert result.file_size_bytes > 0
    assert result.saved_path is not None


def test_supported_mp3_passes():
    result = validate_upload(b"\xff\xfb\x90\x00" * 100, "test.mp3")
    assert result.valid is True
    assert result.extension == ".mp3"


def test_unsupported_txt_fails():
    result = validate_upload(b"hello world", "note.txt")
    assert result.valid is False
    assert result.error == "unsupported_file_type"


def test_no_extension_fails():
    result = validate_upload(b"data", "noextension")
    assert result.valid is False
    assert result.error == "unsupported_file_type"


def test_file_too_large_fails():
    from app.config import MAX_UPLOAD_SIZE_BYTES
    big = b"x" * (MAX_UPLOAD_SIZE_BYTES + 1)
    result = validate_upload(big, "big.wav")
    assert result.valid is False
    assert result.error == "file_too_large"


def test_safe_filename_generated():
    result = validate_upload(b"dummy", "test.wav")
    assert result.valid is True
    saved = Path(result.saved_path)
    assert saved.parent.name == "uploads"
    # The saved filename should be a UUID stem + the original extension
    assert saved.name.endswith(".wav")
    assert len(saved.stem) == 32  # UUID hex


def test_path_traversal_prevented():
    result = validate_upload(b"dummy", "../../../etc/passwd.wav")
    assert result.valid is True
    saved = Path(result.saved_path)
    assert ".." not in str(saved)
    assert saved.parent.name == "uploads"


def test_sha256_generated():
    import hashlib
    content = b"predictable content"
    result = validate_upload(content, "test.wav")
    assert result.valid is True
    expected = hashlib.sha256(content).hexdigest()
    assert result.sha256 == expected


def test_video_extension_warns():
    result = validate_upload(b"\x00" * 1000, "video.mp4")
    assert result.valid is True
    assert result.is_video is True
    assert any("video" in w.lower() for w in result.warnings)
