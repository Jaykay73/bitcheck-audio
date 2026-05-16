import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.config import MODEL_FALLBACK_PATHS

logger = logging.getLogger(__name__)

EXPECTED_FEATURE_COUNT = 26

_model_cache: Optional[object] = None
_model_metadata_cache: Optional[dict] = None


@dataclass
class ModelLoadResult:
    model_found: bool = False
    model_path: Optional[str] = None
    model_type: Optional[str] = None
    classes: Optional[list] = None
    n_features_in: Optional[int] = None
    feature_importances: Optional[list] = None
    warnings: list = field(default_factory=list)


def load_model() -> ModelLoadResult:
    """Load the BitCheck Random Forest model with fallback paths and caching."""
    global _model_cache, _model_metadata_cache

    # Return cached result if available
    if _model_cache is not None and _model_metadata_cache is not None:
        return ModelLoadResult(
            model_found=True,
            model_path=_model_metadata_cache.get("model_path"),
            model_type=_model_metadata_cache.get("model_type"),
            classes=_model_metadata_cache.get("classes"),
            n_features_in=_model_metadata_cache.get("n_features_in"),
            feature_importances=_model_metadata_cache.get("feature_importances"),
        )

    warnings: list = []

    resolved_path = _find_model_file()
    if resolved_path is None:
        return ModelLoadResult(
            model_found=False,
            warnings=[
                "Audio model file was not found. "
                "Place BitcheckDeepfake.joblib inside the models directory."
            ],
        )

    try:
        import joblib
        model = joblib.load(resolved_path)
    except Exception as e:
        logger.error("Failed to load model from %s: %s", resolved_path, e)
        return ModelLoadResult(
            model_found=False,
            model_path=resolved_path,
            warnings=[f"Model file found but could not be loaded: {e}"],
        )

    # --- Extract model metadata ---
    model_type = type(model).__name__

    classes = None
    if hasattr(model, "classes_"):
        classes = model.classes_.tolist() if hasattr(model.classes_, "tolist") else list(model.classes_)

    n_features_in = None
    if hasattr(model, "n_features_in_"):
        n_features_in = int(model.n_features_in_)
        if n_features_in != EXPECTED_FEATURE_COUNT:
            warnings.append(
                f"Model expects {n_features_in} features, "
                f"but the extraction pipeline produces {EXPECTED_FEATURE_COUNT}. "
                "Feature mismatch may cause incorrect predictions."
            )

    feature_importances = None
    if hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        feature_importances = fi.tolist() if hasattr(fi, "tolist") else list(fi)

    # Validate required methods
    if not hasattr(model, "predict"):
        return ModelLoadResult(
            model_found=False,
            model_path=resolved_path,
            warnings=["Loaded object does not have a 'predict' method."],
        )

    has_proba = hasattr(model, "predict_proba")
    if not has_proba:
        warnings.append("Model does not support predict_proba. Probabilities will be unavailable.")

    # Cache the model
    _model_cache = model
    _model_metadata_cache = {
        "model_path": resolved_path,
        "model_type": model_type,
        "classes": classes,
        "n_features_in": n_features_in,
        "feature_importances": feature_importances,
    }

    logger.info(
        "Model loaded: type=%s classes=%s features=%d",
        model_type, classes, n_features_in,
    )

    return ModelLoadResult(
        model_found=True,
        model_path=resolved_path,
        model_type=model_type,
        classes=classes,
        n_features_in=n_features_in,
        feature_importances=feature_importances,
        warnings=warnings,
    )


def get_cached_model() -> Optional[object]:
    """Return the cached model instance, or None if not loaded."""
    return _model_cache


def clear_model_cache() -> None:
    """Clear the cached model (useful for testing)."""
    global _model_cache, _model_metadata_cache
    _model_cache = None
    _model_metadata_cache = None


def _find_model_file() -> Optional[str]:
    """Search fallback paths for the model file. Returns the first match."""
    for path in MODEL_FALLBACK_PATHS:
        if Path(path).exists():
            return path
    return None
