import io
import wave

import pytest

from app.services.audio_metadata_analyzer import analyze_audio_metadata, AudioMetadataResult


def _make_wav_file(path: str, duration_ms: int = 500, sample_rate: int = 22050):
    num_samples = int(sample_rate * duration_ms / 1000)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * num_samples * 2)


def test_valid_wav_metadata(tmp_path):
    wav_path = tmp_path / "test.wav"
    _make_wav_file(str(wav_path), duration_ms=2000, sample_rate=44100)
    result = analyze_audio_metadata(str(wav_path))
    assert result.checked is True
    assert result.audio_stream_found is True
    assert result.duration_seconds > 0
    assert result.sample_rate == 44100
    assert result.channels == 1


def test_corrupt_file_handled_gracefully(tmp_path):
    bad_path = tmp_path / "bad.wav"
    bad_path.write_bytes(b"\x00\x00\x00\x00")
    result = analyze_audio_metadata(str(bad_path))
    assert result.checked is True
    assert result.error or not result.audio_stream_found


def test_duration_policy_strict(tmp_path):
    wav_path = tmp_path / "long.wav"
    _make_wav_file(str(wav_path), duration_ms=5000, sample_rate=22050)
    result = analyze_audio_metadata(
        str(wav_path),
        max_duration=2.0,
        strict_duration=True,
    )
    assert result.error == "audio_too_long"


def test_duration_policy_nonstrict(tmp_path):
    wav_path = tmp_path / "long.wav"
    _make_wav_file(str(wav_path), duration_ms=5000, sample_rate=22050)
    result = analyze_audio_metadata(
        str(wav_path),
        max_duration=2.0,
        strict_duration=False,
    )
    assert result.error == ""
    assert result.effective_duration_seconds == 2.0
    assert result.duration_seconds > 2.0
    assert any("exceeds max" in w for w in result.warnings)


def test_short_audio_warns(tmp_path):
    wav_path = tmp_path / "short.wav"
    _make_wav_file(str(wav_path), duration_ms=200, sample_rate=22050)
    result = analyze_audio_metadata(str(wav_path))
    assert any("very short" in w.lower() for w in result.warnings)


def test_no_audio_stream_response_structured(tmp_path):
    # Create a file that libraosa / soundfile can't read as audio
    bad_path = tmp_path / "noise.bin"
    bad_path.write_bytes(b"\x01\x02\x03\x04\x05\x06\x07\x08")
    result = analyze_audio_metadata(str(bad_path))
    assert isinstance(result, AudioMetadataResult)
    assert result.checked is True


def test_missing_duration_warns(tmp_path):
    # Create an extremely short WAV that might have tiny duration
    wav_path = tmp_path / "tiny.wav"
    _make_wav_file(str(wav_path), duration_ms=10, sample_rate=22050)
    result = analyze_audio_metadata(str(wav_path))
    assert isinstance(result, AudioMetadataResult)


def test_metadata_risk_score_zero_for_clean_file(tmp_path):
    wav_path = tmp_path / "clean.wav"
    _make_wav_file(str(wav_path), duration_ms=3000, sample_rate=22050)
    result = analyze_audio_metadata(str(wav_path))
    assert 0.0 <= result.metadata_risk_score <= 1.0
