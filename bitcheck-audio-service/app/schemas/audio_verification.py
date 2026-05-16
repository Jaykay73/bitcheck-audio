from pydantic import BaseModel, Field
from typing import Optional


class InputInfo(BaseModel):
    filename: str
    sha256: str
    extension: str
    mime_type: str
    file_size_bytes: int


class FileValidationInfo(BaseModel):
    valid: bool
    warnings: list = []


class AudioMetadataInfo(BaseModel):
    checked: bool = True
    duration_seconds: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    codec: str = ""
    bitrate: int = 0
    format: str = ""
    metadata_risk_score: float = 0.0
    flags: list = []
    warnings: list = []


class AudioPreprocessingInfo(BaseModel):
    checked: bool = True
    status: str = ""
    target_sample_rate: int = 22050
    mono: bool = True
    duration_used_seconds: float = 0.0
    normalized_audio_path: str = ""
    warnings: list = []


class AudioQualityInfo(BaseModel):
    checked: bool = True
    rms_energy: float = 0.0
    silence_ratio: float = 0.0
    clipping_ratio: float = 0.0
    snr_proxy: float = 0.0
    quality_risk_score: float = 0.0
    flags: list = []
    warnings: list = []


class FeatureExtractionInfo(BaseModel):
    checked: bool = True
    features_found: bool = False
    feature_count: int = 0
    feature_names: list = []
    features: Optional[dict] = None
    warnings: list = []


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class ModelAnalysisInfo(BaseModel):
    checked: bool = True
    model_found: bool = False
    model_type: Optional[str] = None
    class_mapping: dict = {}
    predicted_label: Optional[str] = None
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    risk_score: Optional[float] = None
    feature_importance_top: list = []
    warnings: list = []


class TrustInfo(BaseModel):
    trust_score: int = 0
    risk_score: float = 0.0
    risk_level: str = ""
    decision: str = ""
    summary: str = ""


class AudioVerifyResponse(BaseModel):
    verification_id: str
    service: str = "BitCheck"
    file_type: str = "audio"
    status: str
    processing_time_ms: Optional[int] = None
    input: InputInfo
    file_validation: FileValidationInfo
    audio_metadata: AudioMetadataInfo
    audio_preprocessing: AudioPreprocessingInfo
    audio_quality: AudioQualityInfo
    feature_extraction: FeatureExtractionInfo
    model_analysis: ModelAnalysisInfo
    trust: TrustInfo
    risk_flags: list = []
    recommended_actions: list = []
    limitations: list = []
    warnings: list = []


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    verification_id: Optional[str] = None
