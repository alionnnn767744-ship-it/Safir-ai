# Safir AI – Hybrid Engine

Arabic educational AI backend built with FastAPI and an OpenAI-compatible provider endpoint.

## Included endpoints

- `GET /` – service status
- `GET /health` – health and AI configuration status
- `GET /v1/capabilities` – current capabilities
- `POST /v1/chat` – educational assistant
- `POST /v1/analyze-lecture` – lecture analysis
- `POST /v1/quiz` – quiz generation
- `POST /v1/solve-image` – image question solving
- `POST /v1/generate-image` – text-to-image generation (requires a separately configured image provider)
- `POST /v1/mind-map` – structured mind-map generation
- `POST /v1/flashcards` – active-recall flashcards
- `POST /v1/study-plan` – personalized study-plan generation

## Deploy on Render

- Runtime: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Set these environment variables in the hosting dashboard:

- `AI_BASE_URL`: `https://generativelanguage.googleapis.com/v1beta/openai`
- `AI_API_KEY`: your newly generated provider key (secret; never commit it)
- `AI_MODEL`: a model enabled for your AI Studio project
- `IMAGE_API_KEY`: secret key for an OpenAI-compatible image provider (server-side only)
- `IMAGE_BASE_URL`: provider API base URL (default `https://api.openai.com/v1`)
- `IMAGE_MODEL`: image model supported by that provider (default `gpt-image-1`)

## Security and limitations

- Never place provider keys in the frontend, APK, repository, or chat.
- This is an initial backend foundation, not a production-ready public service.
- Before public use, add user authentication, request quotas/rate limits, strict CORS origins, logging controls, and abuse protection.
- Do not send private or sensitive student data to third-party AI services.
- Voice currently depends on browser/client speech features; real-time server voice is not implemented.
- Persistent learner progress and study sessions are available through the learner API; the frontend must send the same learner UUID to use personalized progress.
- Image generation requires a compatible image provider and separate server-side credentials.
