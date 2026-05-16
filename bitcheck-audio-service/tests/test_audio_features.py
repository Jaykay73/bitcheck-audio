import wave
import numpy as np
import pytest

from app.services.audio_feature_extractor import (
    extract_features,
    FEATURE_NAMES,
    features_to_dataframe,
    AudioFeatureResult,
)


def _make_wav(path: str, duration_ms: int = 2000, sr: int = 22050, amp: float = 0.3):
    num_samples = int(sr * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, num_samples, endpoint=False)
    y = (np.sin(2 * np.pi * 440 * t) * amp).astype(np.float32)
    y_int = (y * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(y_int.tobytes())


def _make_silent_wav(path: str, duration_ms: int = 1000, sr: int = 22050):
    num_samples = int(sr * duration_ms / 1000)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00" * num_samples * 2)


def test_extractor_returns_exactly_26_features(tmp_path):
    wav_path = tmp_path / "test.wav"
    _make_wav(str(wav_path))
    result = extract_features(str(wav_path))
    assert result.features_found is True
    assert result.feature_count == 26


def test_feature_names_match_expected(tmp_path):
    wav_path = tmp_path / "test.wav"
    _make_wav(str(wav_path))
    result = extract_features(str(wav_path))
    assert result.feature_names == FEATURE_NAMES
    assert len(result.feature_names) == 26


def test_non_silent_audio_produces_nonzero_features(tmp_path):
    wav_path = tmp_path / "tone.wav"
    _make_wav(str(wav_path), amp=0.5)
    result = extract_features(str(wav_path), return_features=True)
    assert result.features is not None
    assert result.features["rms"] > 0.001
    # Spectral centroid of a 440 Hz tone should be around 440
    assert result.features["spectral_centroid"] > 100


def test_silent_audio_does_not_crash(tmp_path):
    wav_path = tmp_path / "silent.wav"
    _make_silent_wav(str(wav_path))
    result = extract_features(str(wav_path), return_features=True)
    assert result.features_found is True
    assert result.feature_count == 26
    # All features should be finite
    for name in FEATURE_NAMES:
        val = result.features[name]
        assert not np.isnan(val), f"{name} is NaN"
        assert not np.isinf(val), f"{name} is inf"


def test_return_features_false_hides_raw_features(tmp_path):
    wav_path = tmp_path / "test.wav"
    _make_wav(str(wav_path))
    result = extract_features(str(wav_path), return_features=False)
    assert result.features_found is True
    assert result.features is None


def test_return_features_true_includes_raw_features(tmp_path):
    wav_path = tmp_path / "test.wav"
    _make_wav(str(wav_path))
    result = extract_features(str(wav_path), return_features=True)
    assert result.features is not None
    assert len(result.features) == 26
    for name in FEATURE_NAMES:
        assert name in result.features


def test_corrupt_file_handled(tmp_path):
    bad_path = tmp_path / "bad.wav"
    bad_path.write_bytes(b"\x00" * 10)
    result = extract_features(str(bad_path))
    assert result.checked is True
    # Should either find no features or fail gracefully
    assert isinstance(result, AudioFeatureResult)


def test_features_to_dataframe_has_correct_shape():
    features = {name: 0.0 for name in FEATURE_NAMES}
    df = features_to_dataframe(features)
    assert df.shape == (1, 26)
    assert list(df.columns) == FEATURE_NAMES
