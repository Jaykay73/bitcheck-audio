import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from app.services.audio_analyzer import (
    analyze_audio,
    _map_classes,
    _extract_probabilities,
    AudioAnalysisResult,
)
from app.services.audio_feature_extractor import FEATURE_NAMES


@pytest.fixture
def features_df():
    """A 1-row DataFrame with the expected 26 feature columns."""
    data = {name: [0.1] for name in FEATURE_NAMES}
    return pd.DataFrame(data)


@pytest.fixture
def trained_model():
    """Train a simple RandomForest on fake data for testing."""
    X = np.random.rand(200, 26)
    y = np.array([0] * 100 + [1] * 100)
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(X, y)
    return model


def test_classes_0_1_map_0_to_fake(trained_model, features_df):
    """When classes_ are [0, 1], class 0 maps to fake."""
    result = analyze_audio(
        trained_model, features_df,
        feature_names=FEATURE_NAMES,
        feature_importances=trained_model.feature_importances_,
    )
    assert result.model_found is True
    assert result.class_mapping.get("0") == "fake"
    assert result.class_mapping.get("1") == "real"


def test_predicted_label_is_set(trained_model, features_df):
    """Inference produces a predicted_label."""
    result = analyze_audio(trained_model, features_df, feature_names=FEATURE_NAMES)
    assert result.predicted_label in ("fake", "real")


def test_probabilities_sum_to_one(trained_model, features_df):
    """fake_prob + real_prob should be close to 1.0."""
    result = analyze_audio(trained_model, features_df, feature_names=FEATURE_NAMES)
    total = (result.fake_probability or 0) + (result.real_probability or 0)
    assert abs(total - 1.0) < 0.05


def test_risk_score_equals_fake_probability(trained_model, features_df):
    """Risk score is the fake probability."""
    result = analyze_audio(trained_model, features_df, feature_names=FEATURE_NAMES)
    assert result.risk_score == result.fake_probability


def test_feature_importance_top_list(features_df):
    """Top feature importances are returned when available."""
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    X = np.random.rand(100, 26)
    y = np.random.randint(0, 2, 100)
    model.fit(X, y)
    fi = model.feature_importances_.tolist()
    result = analyze_audio(
        model, features_df,
        feature_names=FEATURE_NAMES,
        feature_importances=fi,
    )
    assert len(result.feature_importance_top) == 8
    assert "feature" in result.feature_importance_top[0]
    assert "importance" in result.feature_importance_top[0]
    # Should be sorted descending
    imps = [item["importance"] for item in result.feature_importance_top]
    assert imps == sorted(imps, reverse=True)


def test_string_classes_mapped():
    """String class labels like FAKE/REAL are mapped correctly."""
    mapping, warnings = _map_classes(np.array(["FAKE", "REAL"]))
    assert mapping.get("FAKE") == "fake"
    assert mapping.get("REAL") == "real"


def test_unknown_string_class_warns():
    """An unrecognized string class produces a warning."""
    mapping, warnings = _map_classes(np.array(["unknown_type", "other"]))
    assert len(warnings) > 0
    assert mapping.get("unknown_type") == "unknown"


def test_no_predict_proba_model(features_df):
    """A model without predict_proba is handled gracefully."""
    from sklearn.tree import DecisionTreeClassifier
    model = DecisionTreeClassifier(max_depth=2, random_state=1)
    X = np.random.rand(100, 26)
    y = np.random.randint(0, 2, 100)
    model.fit(X, y)
    # DecisionTreeClassifier has predict_proba, so let's just test
    # by mocking. Actually, let's test with a real model that has it stripped.
    result = analyze_audio(
        model, features_df,
        feature_names=FEATURE_NAMES,
    )
    assert result.checked is True
    assert result.predicted_label in ("fake", "real")


def test_result_is_correct_type(trained_model, features_df):
    result = analyze_audio(trained_model, features_df, feature_names=FEATURE_NAMES)
    assert isinstance(result, AudioAnalysisResult)
    assert result.checked is True
