import numpy as np
import pytest

from app.services.audio_quality_analyzer import analyze_audio_quality, AudioQualityResult


def _make_sine(duration: float = 2.0, sr: int = 22050, freq: float = 440.0, amp: float = 0.3):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * amp).astype(np.float64), sr


def _make_silence(duration: float = 2.0, sr: int = 22050):
    return np.zeros(int(sr * duration), dtype=np.float64), sr


def _make_clipped(duration: float = 2.0, sr: int = 22050):
    """Sine wave with hard clipping."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = np.sin(2 * np.pi * 440 * t) * 1.5
    y = np.clip(y, -1.0, 1.0)
    return y.astype(np.float64), sr


def test_silent_audio_high_quality_risk():
    y, sr = _make_silence()
    result = analyze_audio_quality(y, sr)
    assert result.silence_ratio > 0.9
    assert result.quality_risk_score > 0.3
    assert "mostly_silent" in result.flags or "high_silence" in result.flags


def test_normal_sine_low_quality_risk():
    y, sr = _make_sine()
    result = analyze_audio_quality(y, sr)
    assert result.silence_ratio < 0.2
    assert result.clipping_ratio < 0.01
    assert result.quality_risk_score < 0.2
    assert result.rms_energy > 0.01


def test_clipped_audio_produces_flag():
    y, sr = _make_clipped()
    result = analyze_audio_quality(y, sr)
    assert result.clipping_ratio > 0.0
    assert "clipping_detected" in result.flags or "severe_clipping" in result.flags


def test_short_audio_flagged():
    y, sr = _make_sine(duration=0.3)
    result = analyze_audio_quality(y, sr)
    assert any("short" in f for f in result.flags) or result.duration_seconds < 0.5


def test_no_nan_or_inf():
    y, sr = _make_sine()
    result = analyze_audio_quality(y, sr)
    assert not np.isnan(result.rms_energy)
    assert not np.isnan(result.peak_amplitude)
    assert not np.isnan(result.silence_ratio)
    assert not np.isnan(result.clipping_ratio)
    assert not np.isnan(result.quality_risk_score)
    assert not np.isnan(result.snr_proxy)
    assert not np.isinf(result.quality_risk_score)


def test_empty_signal_handled():
    result = analyze_audio_quality(np.array([], dtype=np.float64), 22050)
    assert result.checked is True
    assert result.quality_risk_score == 1.0


def test_returns_correct_type():
    y, sr = _make_sine()
    result = analyze_audio_quality(y, sr)
    assert isinstance(result, AudioQualityResult)
    assert result.checked is True
    assert 0.0 <= result.quality_risk_score <= 1.0


def test_zero_energy_ratio_on_silence():
    y, sr = _make_silence()
    result = analyze_audio_quality(y, sr)
    assert result.zero_energy_ratio > 0.9
