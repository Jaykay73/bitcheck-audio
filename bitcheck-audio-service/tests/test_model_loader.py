import pytest
import numpy as np

from app.services.audio_model_loader import (
    load_model,
    clear_model_cache,
    _find_model_file,
    ModelLoadResult,
)


@pytest.fixture(autouse=True)
def clear_cache():
    """Ensure cache is cleared between tests."""
    clear_model_cache()
    yield
    clear_model_cache()


def test_missing_model_returns_warning(monkeypatch):
    """When no model file exists, load_model returns model_found=False."""
    monkeypatch.setattr(
        "app.services.audio_model_loader._find_model_file",
        lambda: None,
    )
    result = load_model()
    assert result.model_found is False
    assert result.model_path is None
    assert len(result.warnings) > 0


def test_load_model_from_path(tmp_path, monkeypatch):
    """A joblib-saved RandomForest can be loaded successfully."""
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    X = np.random.rand(100, 26)
    y = np.random.randint(0, 2, 100)
    model = RandomForestClassifier(n_estimators=10, random_state=1)
    model.fit(X, y)

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, str(model_path))

    monkeypatch.setattr(
        "app.services.audio_model_loader._find_model_file",
        lambda: str(model_path),
    )

    result = load_model()
    assert result.model_found is True
    assert result.model_type == "RandomForestClassifier"
    assert result.classes is not None
    assert len(result.classes) == 2
    assert result.n_features_in == 26


def test_cached_loading_returns_same_result(tmp_path, monkeypatch):
    """Second call to load_model uses cache."""
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    X = np.random.rand(50, 26)
    y = np.random.randint(0, 2, 50)
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(X, y)

    model_path = tmp_path / "cached_model.joblib"
    joblib.dump(model, str(model_path))

    call_count = 0
    original_find = _find_model_file

    def counting_find():
        nonlocal call_count
        call_count += 1
        return str(model_path)

    monkeypatch.setattr(
        "app.services.audio_model_loader._find_model_file",
        counting_find,
    )

    result1 = load_model()
    result2 = load_model()

    assert result1.model_found is True
    assert result2.model_found is True
    # The find function should only be called once due to caching
    assert call_count == 1


def test_feature_count_mismatch_warns(tmp_path, monkeypatch):
    """If model expects != 26 features, a warning is raised."""
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    X = np.random.rand(100, 10)
    y = np.random.randint(0, 2, 100)
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(X, y)

    model_path = tmp_path / "wrong_features.joblib"
    joblib.dump(model, str(model_path))

    monkeypatch.setattr(
        "app.services.audio_model_loader._find_model_file",
        lambda: str(model_path),
    )

    result = load_model()
    assert result.model_found is True
    assert result.n_features_in == 10
    assert any("mismatch" in w.lower() for w in result.warnings)


def test_feature_importances_extracted(tmp_path, monkeypatch):
    """Feature importances are extracted from the model."""
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    X = np.random.rand(50, 26)
    y = np.random.randint(0, 2, 50)
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(X, y)

    model_path = tmp_path / "fi_model.joblib"
    joblib.dump(model, str(model_path))

    monkeypatch.setattr(
        "app.services.audio_model_loader._find_model_file",
        lambda: str(model_path),
    )

    result = load_model()
    assert result.model_found is True
    assert result.feature_importances is not None
    assert len(result.feature_importances) == 26


def test_result_is_model_load_result():
    """load_model always returns a ModelLoadResult."""
    result = load_model()
    assert isinstance(result, ModelLoadResult)
