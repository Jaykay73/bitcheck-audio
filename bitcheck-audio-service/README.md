# BitCheck Audio Verification API

AI-powered audio verification microservice that detects AI-generated / deepfake speech using a Random Forest classifier trained on 26 spectral and MFCC audio features.

## Quick Start

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860
```

## Endpoints

| Method | Path              | Description                |
|--------|-------------------|----------------------------|
| GET    | /                 | Service info               |
| GET    | /health           | Health check               |
| POST   | /verify/audio     | Upload and verify audio    |

## Environment

Copy `.env.example` to `.env` and adjust as needed.

## Docker

```bash
docker build -t bitcheck-audio .
docker run -p 7860:7860 bitcheck-audio
```

## Model

Place `BitcheckDeepfake.joblib` in the `models/` directory.
