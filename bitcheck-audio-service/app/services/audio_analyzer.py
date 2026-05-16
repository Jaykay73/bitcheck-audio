import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Keywords for inferring fake/real from string class labels
FAKE_KEYWORDS = {"fake", "ai", "ai_generated", "deepfake", "synthetic", "generated"}
REAL_KEYWORDS = {"real", "human", "authentic", "genuine"}


@dataclass
class AudioAnalysisResult:
    checked: bool = True
    model_found: bool = False
    model_type: Optional[str] = None
    class_mapping: dict = field(default_factory=dict)
    predicted_label: Optional[str] = None
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    risk_score: Optional[float] = None
    confidence: Optional[float] = None
    feature_importance_top: list = field(default_factory=list)
    raw_probabilities: Optional[dict] = None
    warnings: list = field(default_factory=list)
    error: str = ""


def analyze_audio(
    model,
    features_df,
    feature_names: list,
    feature_importances: Optional[list] = None,
) -> AudioAnalysisResult:
    """Run inference and map model output to fake/real probabilities."""
    warnings: list = []

    model_type = type(model).__name__

    # --- Class mapping ---
    classes = None
    if hasattr(model, "classes_"):
        classes = model.classes_

    class_mapping, mapping_warnings = _map_classes(classes)
    warnings.extend(mapping_warnings)

    # --- Predict ---
    predicted_label = None
    fake_probability = None
    real_probability = None
    risk_score = None
    confidence = None
    raw_probabilities = None

    try:
        predicted_class = model.predict(features_df)[0]
    except Exception as e:
        return AudioAnalysisResult(
            model_found=True,
            model_type=model_type,
            class_mapping=class_mapping,
            error=f"Model prediction failed: {e}",
            warnings=warnings + [f"Prediction error: {e}"],
        )

    has_proba = hasattr(model, "predict_proba")

    if has_proba:
        try:
            proba = model.predict_proba(features_df)[0]
            confidence = float(np.max(proba))
            raw_probabilities = {
                str(cls): float(p) for cls, p in zip(classes, proba)
            }
            fake_probability, real_probability = _extract_probabilities(
                proba, classes, class_mapping
            )
            predicted_label = _predict_label(
                predicted_class, class_mapping
            )
            risk_score = fake_probability
        except Exception as e:
            warnings.append(f"predict_proba failed: {e}. Using predict only.")
            has_proba = False

    if not has_proba:
        predicted_label = _predict_label(predicted_class, class_mapping)
        if predicted_label == "fake":
            fake_probability = 1.0
            real_probability = 0.0
            risk_score = 1.0
            confidence = 1.0
        elif predicted_label == "real":
            fake_probability = 0.0
            real_probability = 1.0
            risk_score = 0.0
            confidence = 1.0
        else:
            risk_score = None
            confidence = None
        warnings.append(
            "probabilities not available; using hard prediction only. "
            "Risk and confidence are approximated."
        )

    # --- Feature importance ---
    feature_importance_top = []
    if feature_importances is not None and len(feature_importances) == len(feature_names):
        pairs = sorted(
            zip(feature_names, feature_importances),
            key=lambda x: x[1],
            reverse=True,
        )
        feature_importance_top = [
            {"feature": name, "importance": round(imp, 6)}
            for name, imp in pairs[:8]
        ]

    logger.info(
        "Inference: label=%s fake_prob=%.3f real_prob=%.3f risk=%.3f conf=%.3f",
        predicted_label, fake_probability or 0, real_probability or 0,
        risk_score or 0, confidence or 0,
    )

    return AudioAnalysisResult(
        checked=True,
        model_found=True,
        model_type=model_type,
        class_mapping=class_mapping,
        predicted_label=predicted_label,
        fake_probability=round(fake_probability, 4) if fake_probability is not None else None,
        real_probability=round(real_probability, 4) if real_probability is not None else None,
        risk_score=round(risk_score, 4) if risk_score is not None else None,
        confidence=round(confidence, 4) if confidence is not None else None,
        feature_importance_top=feature_importance_top,
        raw_probabilities=raw_probabilities,
        warnings=warnings,
    )


def _map_classes(classes) -> tuple:
    """Map model classes to fake/real labels. Returns (mapping, warnings)."""
    warnings: list = []
    mapping: dict = {}

    if classes is None:
        warnings.append("Model has no classes_ attribute. Cannot map predictions.")
        return mapping, warnings

    if len(classes) != 2:
        warnings.append(
            f"Model has {len(classes)} classes (expected 2). "
            "Class mapping may be unreliable."
        )

    for cls in classes:
        if isinstance(cls, (int, np.integer)):
            if int(cls) == 0:
                mapping[str(cls)] = "fake"
            elif int(cls) == 1:
                mapping[str(cls)] = "real"
            else:
                mapping[str(cls)] = f"class_{cls}"
                warnings.append(f"Unexpected integer class: {cls}")
        elif isinstance(cls, str):
            lowered = cls.lower().strip()
            if lowered in FAKE_KEYWORDS:
                mapping[cls] = "fake"
            elif lowered in REAL_KEYWORDS:
                mapping[cls] = "real"
            else:
                mapping[cls] = "unknown"
                warnings.append(
                    f"Could not determine fake/real mapping for class '{cls}'. "
                    "Returning raw probabilities."
                )
        else:
            mapping[str(cls)] = "unknown"
            warnings.append(f"Unexpected class type for '{cls}'.")

    if not warnings:
        warnings_list = []
    else:
        warnings_list = warnings

    return mapping, warnings_list


def _extract_probabilities(proba: np.ndarray, classes, mapping: dict) -> tuple:
    """Extract fake and real probabilities from a probability array."""
    fake_prob = 0.0
    real_prob = 0.0

    for cls, prob in zip(classes, proba):
        label = mapping.get(str(cls), "unknown")
        if label == "fake":
            fake_prob = max(fake_prob, float(prob))
        elif label == "real":
            real_prob = max(real_prob, float(prob))

    # If mapping didn't find fake/real labels, try positional fallback
    if "fake" not in mapping.values() and len(classes) == 2:
        fake_prob = float(proba[0])
        real_prob = float(proba[1])

    return fake_prob, real_prob


def _predict_label(predicted_class, mapping: dict) -> Optional[str]:
    """Convert a predicted class to a label string."""
    key = str(predicted_class)
    return mapping.get(key, str(predicted_class))
