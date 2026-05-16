import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

AUDIO_RISK_WEIGHTS = {
    "model_risk": 0.75,
    "audio_quality_risk": 0.15,
    "metadata_risk": 0.10,
}

RISK_LEVELS = [
    (80, "Likely Authentic", "approve"),
    (60, "Low Risk", "approve"),
    (40, "Suspicious", "review"),
    (20, "High Risk", "manual_review"),
    (0, "Very High Risk", "manual_review"),
]


@dataclass
class TrustResult:
    trust_score: int = 0
    risk_score: float = 0.0
    risk_level: str = ""
    decision: str = ""
    summary: str = ""
    flags: list = field(default_factory=list)


def compute_trust(
    model_risk: float | None = None,
    quality_risk: float | None = None,
    metadata_risk: float | None = None,
    fake_probability: float | None = None,
    model_found: bool = False,
    is_mostly_silent: bool = False,
    is_very_short: bool = False,
    quality_flags: list | None = None,
    metadata_flags: list | None = None,
    duration_seconds: float = 0.0,
    warnings_count: int = 0,
) -> TrustResult:
    """Compute a final trust score from model, quality, and metadata signals."""
    flags: list = []
    _quality_flags = quality_flags or []
    _metadata_flags = metadata_flags or []

    # --- Determine available risks and normalize weights ---
    available: dict = {}
    if model_risk is not None and model_found:
        available["model_risk"] = model_risk
    if quality_risk is not None:
        available["audio_quality_risk"] = quality_risk
    if metadata_risk is not None:
        available["metadata_risk"] = metadata_risk

    if available:
        total_weight = sum(AUDIO_RISK_WEIGHTS[k] for k in available)
        combined_risk = sum(
            AUDIO_RISK_WEIGHTS[k] * v / total_weight
            for k, v in available.items()
        )
    else:
        combined_risk = 0.5

    # --- Apply override rules ---
    overridden_level: str | None = None
    overridden_decision: str | None = None
    override_reason: str | None = None

    # 1. High fake probability overrides
    if fake_probability is not None and model_found:
        if fake_probability >= 0.85:
            overridden_level = "High Risk"
            overridden_decision = "manual_review"
            override_reason = "Model predicted AI-generated speech with high confidence."
            flags.append(override_reason)
        elif fake_probability >= 0.70:
            overridden_level = "Suspicious"
            overridden_decision = "review"
            override_reason = "Model leans toward AI-generated speech."
            flags.append(override_reason)

    # 2. Low fake probability + good quality → can be trusted
    if fake_probability is not None and model_found and fake_probability < 0.40:
        if quality_risk is not None and quality_risk < 0.2:
            if overridden_level is None or overridden_level in ("Suspicious", "Low Risk"):
                overridden_level = "Low Risk"
                overridden_decision = "approve"
                override_reason = "Low model risk with good audio quality."
                flags.append(override_reason)

    # 3. Silent or too-short audio forces review
    if is_mostly_silent:
        overridden_level = "Suspicious"
        overridden_decision = "review"
        override_reason = "Audio is mostly silent with insufficient useful speech."
        flags.append(override_reason)
    elif is_very_short and duration_seconds < 1.0:
        overridden_level = "Suspicious"
        overridden_decision = "review"
        override_reason = "Audio is too short for reliable verification."
        flags.append(override_reason)

    # 4. Model missing → insufficient evidence
    if not model_found:
        overridden_level = "Suspicious"
        overridden_decision = "review"
        override_reason = "Audio model inference was unavailable."
        flags.append(override_reason)

    # --- Resolve final level ---
    if overridden_level is not None:
        risk_level = overridden_level
        decision = overridden_decision or "review"
    else:
        trust = round((1.0 - combined_risk) * 100)
        risk_level, decision = _trust_to_level(trust)

    trust_score = round((1.0 - combined_risk) * 100)
    risk_score = round(combined_risk, 4)

    # Clamp trust_score to 0–100
    trust_score = max(0, min(100, trust_score))

    # --- Generate summary ---
    summary = _generate_summary(
        model_found=model_found,
        fake_probability=fake_probability,
        risk_level=risk_level,
        is_mostly_silent=is_mostly_silent,
        is_very_short=is_very_short,
        combined_risk=combined_risk,
        override_reason=override_reason,
    )

    logger.info(
        "Trust: score=%d risk=%.2f level=%s decision=%s flags=%d",
        trust_score, risk_score, risk_level, decision, len(flags),
    )

    return TrustResult(
        trust_score=trust_score,
        risk_score=risk_score,
        risk_level=risk_level,
        decision=decision,
        summary=summary,
        flags=flags,
    )


def _trust_to_level(trust: int) -> tuple:
    """Map a 0–100 trust score to a risk level and decision."""
    for threshold, level, decision in RISK_LEVELS:
        if trust >= threshold:
            return level, decision
    return "Very High Risk", "manual_review"


def _generate_summary(
    model_found: bool,
    fake_probability: float | None,
    risk_level: str,
    is_mostly_silent: bool,
    is_very_short: bool,
    combined_risk: float,
    override_reason: str | None,
) -> str:
    """Generate a human-readable summary of the trust assessment."""
    parts: list = []

    if is_mostly_silent:
        parts.append("The audio is mostly silent and contains insufficient useful speech for reliable verification.")
    elif is_very_short:
        parts.append("The audio is very short, which limits verification reliability.")

    if not model_found:
        parts.append("The Random Forest audio model was not available, so model-based inference could not be performed.")
    elif fake_probability is not None:
        if fake_probability >= 0.70:
            parts.append(
                f"The audio model indicates a {fake_probability:.0%} probability of AI-generated speech."
            )
        elif fake_probability < 0.30:
            parts.append(
                f"The audio model indicates a {1.0 - fake_probability:.0%} probability of human speech."
            )
        else:
            parts.append(
                "The audio model shows mixed signals between human and AI-generated speech."
            )

    if combined_risk > 0.6:
        parts.append("Multiple risk signals are elevated.")
    elif combined_risk < 0.3:
        parts.append("Overall risk signals are low.")
    else:
        parts.append("Some risk signals are present but not conclusive.")

    if not parts:
        return "Trust assessment completed. Review the detailed scores for more context."

    return " ".join(parts)
