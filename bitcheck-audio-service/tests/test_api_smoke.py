import pytest
from httpx import ASGITransport, AsyncClient

import sys
sys.path.insert(0, "")

from main import app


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
