import pytest

from app.services.trust_scorer import compute_trust, TrustResult, _trust_to_level


def test_high_fake_probability_gives_high_risk():
    result = compute_trust(
        model_risk=0.9,
        quality_risk=0.1,
        metadata_risk=0.1,
        fake_probability=0.92,
        model_found=True,
    )
    assert result.risk_level in ("High Risk", "Very High Risk")
    assert result.decision == "manual_review"


def test_medium_fake_probability_gives_suspicious():
    result = compute_trust(
        model_risk=0.65,
        quality_risk=0.2,
        metadata_risk=0.1,
        fake_probability=0.75,
        model_found=True,
    )
    assert result.risk_level in ("Suspicious", "High Risk")
    assert result.decision in ("review", "manual_review")


def test_low_fake_prob_good_quality_gives_low_risk():
    result = compute_trust(
        model_risk=0.15,
        quality_risk=0.1,
        metadata_risk=0.05,
        fake_probability=0.20,
        model_found=True,
    )
    assert result.risk_level in ("Low Risk", "Likely Authentic")
    assert result.decision == "approve"


def test_missing_model_gives_suspicious():
    result = compute_trust(
        model_risk=None,
        quality_risk=0.1,
        metadata_risk=0.05,
        fake_probability=None,
        model_found=False,
    )
    assert result.risk_level == "Suspicious"
    assert result.decision == "review"


def test_silent_audio_forces_review():
    result = compute_trust(
        model_risk=0.2,
        quality_risk=0.9,
        metadata_risk=0.1,
        fake_probability=0.10,
        model_found=True,
        is_mostly_silent=True,
    )
    assert result.decision == "review"


def test_very_short_audio_forces_review():
    result = compute_trust(
        model_risk=0.3,
        fake_probability=0.50,
        model_found=True,
        is_very_short=True,
        duration_seconds=0.3,
    )
    assert result.decision == "review"


def test_dynamic_weight_normalization():
    """When only model risk is available, it should still compute."""
    result = compute_trust(
        model_risk=0.8,
        quality_risk=None,
        metadata_risk=None,
        fake_probability=0.75,
        model_found=True,
    )
    assert 0.0 <= result.risk_score <= 1.0
    assert 0 <= result.trust_score <= 100


def test_no_signals_gives_middle():
    result = compute_trust(model_found=False)
    assert result.risk_score == 0.5
    assert result.trust_score == 50


def test_trust_to_level_extremes():
    assert _trust_to_level(100)[0] == "Likely Authentic"
    assert _trust_to_level(85)[0] == "Likely Authentic"
    assert _trust_to_level(75)[0] == "Low Risk"
    assert _trust_to_level(55)[0] == "Suspicious"
    assert _trust_to_level(35)[0] == "High Risk"
    assert _trust_to_level(10)[0] == "Very High Risk"


def test_summary_contains_qualifying_language():
    result = compute_trust(
        model_risk=0.8,
        quality_risk=0.3,
        metadata_risk=0.2,
        fake_probability=0.82,
        model_found=True,
    )
    # Summary should not claim absolute certainty
    assert "definitely" not in result.summary.lower()
    assert "certainly" not in result.summary.lower()
    assert "guaranteed" not in result.summary.lower()


def test_result_is_correct_type():
    result = compute_trust(model_found=True, model_risk=0.5, fake_probability=0.5)
    assert isinstance(result, TrustResult)
    assert result.risk_score is not None
    assert result.trust_score is not None
