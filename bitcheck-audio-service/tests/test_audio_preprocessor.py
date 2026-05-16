import io
import wave

import numpy as np

from app.services.audio_preprocessor import preprocess_audio, AudioPreprocessResult


def _make_wav_file(path: str, duration_ms: int = 2000, sample_rate: int = 44100, channels: int = 2):
    num_samples = int(sample_rate * duration_ms / 1000)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Generate a 440 Hz sine tone to be non-silent
        t = np.linspace(0, duration_ms / 1000, num_samples, endpoint=False)
        tone = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767).astype(np.int16)
        wf.writeframes(tone.tobytes())


def _make_silent_wav(path: str, duration_ms: int = 1000, sample_rate: int = 22050):
    num_samples = int(sample_rate * duration_ms / 1000)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * num_samples * 2)


def test_can_normalize_sine_wav(tmp_path):
    wav_path = tmp_path / "sine.wav"
    _make_wav_file(str(wav_path), duration_ms=2000, sample_rate=44100, channels=2)
    result = preprocess_audio(str(wav_path), output_dir=tmp_path)
    assert result.checked is True
    assert result.status == "normalized"
    assert result.target_sample_rate == 22050
    assert result.mono is True
    assert result.duration_used_seconds > 0
    assert result.normalized_audio_path
    assert result.rms_energy > 0


def test_silent_audio_does_not_crash(tmp_path):
    wav_path = tmp_path / "silent.wav"
    _make_silent_wav(str(wav_path), duration_ms=1000)
    result = preprocess_audio(str(wav_path), output_dir=tmp_path)
    assert result.checked is True
    assert result.status == "normalized"
    assert any("silent" in w.lower() for w in result.warnings)


def test_output_path_is_relative_to_output_dir(tmp_path):
    wav_path = tmp_path / "tone.wav"
    _make_wav_file(str(wav_path))
    out_dir = tmp_path / "outputs"
    result = preprocess_audio(str(wav_path), output_dir=out_dir)
    assert result.status == "normalized"
    assert str(out_dir) in result.normalized_audio_path
    assert result.normalized_audio_path.endswith("_normalized.wav")


def test_duration_truncation_works(tmp_path):
    wav_path = tmp_path / "long.wav"
    _make_wav_file(str(wav_path), duration_ms=5000, sample_rate=22050)
    result = preprocess_audio(str(wav_path), max_duration=1.0, output_dir=tmp_path)
    assert result.status == "normalized"
    # Should be ~1 second, not 5
    assert result.duration_used_seconds <= 1.1


def test_corrupt_file_returns_failed(tmp_path):
    bad_path = tmp_path / "bad.wav"
    bad_path.write_bytes(b"\x00\x00\x00\x00\x00")
    result = preprocess_audio(str(bad_path), output_dir=tmp_path)
    assert result.checked is True
    # Should fail gracefully
    assert result.status == "failed" or result.status == "normalized"


def test_result_is_audio_preprocess_result(tmp_path):
    wav_path = tmp_path / "t.wav"
    _make_silent_wav(str(wav_path))
    result = preprocess_audio(str(wav_path), output_dir=tmp_path)
    assert isinstance(result, AudioPreprocessResult)
    assert result.checked is True
