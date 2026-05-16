import io
import wave

import pytest
from httpx import ASGITransport, AsyncClient

import sys
sys.path.insert(0, "")

from main import app


def _make_wav_bytes(duration_ms: int = 500, sample_rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    num_samples = int(sample_rate * duration_ms / 1000)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * num_samples * 2)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_root_returns_200():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "BitCheck Audio Verification API"
    assert data["status"] == "running"
    assert data["version"] == "1.0.0"


@pytest.mark.asyncio
async def test_health_returns_200():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "audio_model_found" in data
    assert "ffmpeg_available" in data
    assert "max_audio_duration_seconds" in data
    assert "target_sample_rate" in data


@pytest.mark.asyncio
async def test_verify_audio_valid_wav():
    transport = ASGITransport(app=app)
    wav_bytes = _make_wav_bytes()
    files = {"file": ("test.wav", wav_bytes, "audio/wav")}
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/verify/audio", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "BitCheck"
    assert data["status"] in ("completed", "completed_with_warnings")
    assert data["file_validation"]["valid"] is True
    assert len(data["input"]["sha256"]) == 64
    # Model is not available during tests; the endpoint must still return 200
    assert "model_analysis" in data
    assert "trust" in data
    assert "limitations" in data


@pytest.mark.asyncio
async def test_verify_audio_unsupported_txt():
    transport = ASGITransport(app=app)
    files = {"file": ("readme.txt", b"hello", "text/plain")}
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/verify/audio", files=files)
    assert response.status_code == 400
    data = response.json()
    assert data["detail"]["error_type"] == "unsupported_file_type"


@pytest.mark.asyncio
async def test_verify_audio_empty_file():
    transport = ASGITransport(app=app)
    files = {"file": ("empty.wav", b"", "audio/wav")}
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/verify/audio", files=files)
    assert response.status_code == 400
    data = response.json()
    assert data["detail"]["error_type"] == "invalid_upload"


@pytest.mark.asyncio
async def test_outputs_missing_file_returns_404():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/outputs/nonexistent.wav")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_outputs_path_traversal_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # URL-encoded path traversal: %2e%2e%2f = ../
        response = await client.get("/outputs/%2e%2e%2fetc%2fpasswd")
    # Should return 400 (invalid) or 404 (not found) — both are safe
    assert response.status_code in (400, 404)


@pytest.mark.asyncio
async def test_outputs_valid_file_served():
    from main import OUTPUT_DIR
    out_path = OUTPUT_DIR / "test_out.wav"
    out_path.write_bytes(_make_wav_bytes())

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/outputs/test_out.wav")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
