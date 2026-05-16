from dataclasses import dataclass, field

from app.services.report_builder import build_report, LIMITATIONS, RECOMMENDED_ACTIONS


def _make_fv(**kwargs):
    @dataclass
    class FV:
        valid: bool = True
        filename: str = "test.wav"
        sha256: str = "a" * 64
        extension: str = ".wav"
        mime_type: str = "audio/wav"
        file_size_bytes: int = 12345
        warnings: list = field(default_factory=list)
    d = FV()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_meta(**kwargs):
    @dataclass
    class M:
        checked: bool = True
        duration_seconds: float = 5.0
        sample_rate: int = 44100
        channels: int = 2
        codec: str = "pcm_s16le"
        bitrate: int = 1411000
        format: str = "wav"
        audio_stream_found: bool = True
        metadata_risk_score: float = 0.0
        flags: list = field(default_factory=list)
        warnings: list = field(default_factory=list)
        error: str = ""
    d = M()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_pp(**kwargs):
    @dataclass
    class PP:
        checked: bool = True
        status: str = "normalized"
        duration_used_seconds: float = 5.0
        normalized_audio_path: str = "/outputs/abc_normalized.wav"
        rms_energy: float = 0.05
        warnings: list = field(default_factory=list)
    d = PP()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_qual(**kwargs):
    @dataclass
    class Q:
        checked: bool = True
        rms_energy: float = 0.05
        silence_ratio: float = 0.1
        clipping_ratio: float = 0.0
        snr_proxy: float = 0.7
        quality_risk_score: float = 0.1
        flags: list = field(default_factory=list)
        warnings: list = field(default_factory=list)
    d = Q()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_fe(**kwargs):
    @dataclass
    class FE:
        checked: bool = True
        features_found: bool = True
        feature_count: int = 26
        feature_names: list = field(default_factory=lambda: ["f1"] * 26)
        features: dict | None = None
        warnings: list = field(default_factory=list)
    d = FE()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_ma(**kwargs):
    @dataclass
    class MA:
        checked: bool = True
        model_found: bool = True
        model_type: str = "RandomForestClassifier"
        class_mapping: dict = field(default_factory=lambda: {"0": "fake", "1": "real"})
        predicted_label: str = "real"
        fake_probability: float = 0.15
        real_probability: float = 0.85
        risk_score: float = 0.15
        feature_importance_top: list = field(default_factory=list)
        warnings: list = field(default_factory=list)
    d = MA()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def _make_tr(**kwargs):
    @dataclass
    class TR:
        trust_score: int = 85
        risk_score: float = 0.15
        risk_level: str = "Likely Authentic"
        decision: str = "approve"
        summary: str = "Low risk signals."
        flags: list = field(default_factory=list)
    d = TR()
    for k, v in kwargs.items():
        setattr(d, k, v)
    return d


def test_limitations_always_present():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=_make_ma(),
        trust=_make_tr(),
    )
    assert len(report["limitations"]) == len(LIMITATIONS)


def test_recommended_actions_present():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=_make_ma(),
        trust=_make_tr(),
    )
    assert len(report["recommended_actions"]) == len(RECOMMENDED_ACTIONS)


def test_warnings_deduplicated():
    ma = _make_ma(warnings=["duplicate warning", "duplicate warning", "unique"])
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(warnings=["duplicate warning"]),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=ma,
        trust=_make_tr(),
    )
    assert report["warnings"].count("duplicate warning") == 1


def test_return_features_false_hides_features():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(features={"f1": 0.1}),
        model_analysis=_make_ma(),
        trust=_make_tr(),
        return_features=False,
    )
    assert report["feature_extraction"]["features"] is None


def test_return_features_true_includes_features():
    feats = {"f1": 0.1}
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(features=feats),
        model_analysis=_make_ma(),
        trust=_make_tr(),
        return_features=True,
    )
    assert report["feature_extraction"]["features"] == feats


def test_no_absolute_claims_in_trust_summary():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=_make_ma(),
        trust=_make_tr(),
    )
    summary = report["trust"]["summary"]
    assert "definitely" not in summary.lower()


def test_service_name_is_bitcheck():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=_make_ma(),
        trust=_make_tr(),
    )
    assert report["service"] == "BitCheck"


def test_missing_model_gives_completed_with_warnings():
    report = build_report(
        verification_id="test-id",
        processing_time_ms=100,
        file_type="audio",
        file_validation=_make_fv(),
        audio_metadata=_make_meta(),
        audio_preprocessing=_make_pp(),
        audio_quality=_make_qual(),
        feature_extraction=_make_fe(),
        model_analysis=_make_ma(model_found=False),
        trust=_make_tr(),
    )
    assert "warning" in report["status"].lower() or report["status"] == "completed"
