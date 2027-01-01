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
- `POST /v1/generate-image` – high-quality text-to-image generation\n- `POST /v1/edit-image` – edit an uploaded image using a natural-language instruction\n- `POST /v1/videos` and `GET /v1/videos/{interaction_id}` – asynchronous text-to-video generation using Gemini Omni on Vertex AI\n- `GET /v1/video-capabilities` – check whether video credentials are configured\n- `POST /v1/code-assist` – programming and code review assistant\n- `POST /v1/math-solver` – specialist mathematics tutor\n- `POST /v1/science-solver` – specialist science tutor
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
- `IMAGE_MODEL`: image model supported by that provider (default `gpt-image-2.6-sunburst`)\n- `GOOGLE_CLOUD_PROJECT`: Google Cloud project ID for Vertex AI video generation\n- `GOOGLE_CLOUD_LOCATION`: Vertex AI location (default `global`)\n- `GOOGLE_SERVICE_ACCOUNT_JSON`: service-account JSON, stored only as a Railway secret\n- `VIDEO_MODEL`: video model (default `gemini-omni-1.2-flash)

## Security and limitations

- Never place provider keys in the frontend, APK, repository, or chat.
- This is an initial backend foundation, not a production-ready public service.
- Before public use, add user authentication, request quotas/rate limits, strict CORS origins, logging controls, and abuse protection.
- Do not send private or sensitive student data to third-party AI services.
- Voice currently depends on browser/client speech features; real-time server voice is not implemented.
- Persistent learner progress and study sessions are available through the learner API; the frontend must send the same learner UUID to use personalized progress.
- Image generation and editing use the configured Gemini API key through the Interactions API. Video generation uses Gemini Omni Flash through the same API key; the Google AI project must have access to the video model and may require a paid tier. Image and video generations can incur usage charges; configure budget controls and verify model availability before enabling high-volume use.
