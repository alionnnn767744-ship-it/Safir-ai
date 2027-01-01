import os
import json
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
VIDEO_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
VIDEO_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "gemini-omni-1.2-flash")
SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=8, max_length=4000)
    duration_seconds: int = Field(default=8, ge=3, le=15)
    aspect_ratio: str = "16:9"
    resolution: str = "720p"

def get_video_access_token():
    if not VIDEO_PROJECT or not SERVICE_ACCOUNT_JSON:
        raise HTTPException(status_code=503, detail="Video generation is not configured. Add GOOGLE_CLOUD_PROJECT and GOOGLE_SERVICE_ACCOUNT_JSON as server-side Railway variables.")
    try:
        import google.auth.transport.requests
        from google.oauth2 import service_account
        info = json.loads(SERVICE_ACCOUNT_JSON)
        credentials = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(google.auth.transport.requests.Request())
        return credentials.token
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Video credentials could not be initialized: {str(exc)[:500]}")

def video_base_url():
    return f"https://aiplatform.googleapis.com/v1beta1/projects/{VIDEO_PROJECT}/locations/{VIDEO_LOCATION}/interactions"

@router.post("/v1/videos")
async def create_video(body: VideoRequest):
    if body.aspect_ratio not in ("16:9", "9:16"):
        raise HTTPException(status_code=400, detail="aspect_ratio must be 16:9 or 9:16.")
    if body.resolution not in ("720p", "1080p"):
        raise HTTPException(status_code=400, detail="resolution must be 720p or 1080p.")
    token = get_video_access_token()
    payload = {
        "model": VIDEO_MODEL,
        "background": True,
        "store": True,
        "input": [{"type": "text", "text": body.prompt}],
        "response_format": [{
            "type": "video",
            "delivery": "inline",
            "aspect_ratio": body.aspect_ratio,
            "resolution": body.resolution,
            "duration": f"{body.duration_seconds}s"
        }],
        "generation_config": {"video_config": {"task": "text_to_video"}}
    }
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(video_base_url(), headers={"Authorization": f"Bearer {token}"}, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Video provider error ({exc.response.status_code}): {exc.response.text[:1000]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not start video generation: {str(exc)}")
    return {"id": data.get("id"), "status": data.get("status", "in_progress"), "model": VIDEO_MODEL}

@router.get("/v1/videos/{interaction_id}")
async def get_video(interaction_id: str):
    if not interaction_id or len(interaction_id) > 256 or "/" in interaction_id:
        raise HTTPException(status_code=400, detail="Invalid video interaction id.")
    token = get_video_access_token()
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.get(f"{video_base_url()}/{interaction_id}", headers={"Authorization": f"Bearer {token}"})
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Video status error ({exc.response.status_code}): {exc.response.text[:1000]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not retrieve video status: {str(exc)}")
    video = None
    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            for item in step.get("content", []):
                if item.get("type") == "video" and item.get("data"):
                    video = {"mime_type": item.get("mime_type", "video/mp4"), "video_base64": item["data"]}
    return {"id": data.get("id"), "status": data.get("status"), "video": video, "model": data.get("model", VIDEO_MODEL)}

@router.get("/v1/video-capabilities")
async def video_capabilities():
    configured = bool(VIDEO_PROJECT and SERVICE_ACCOUNT_JSON)
    return {"available": configured, "provider": "Google Cloud Vertex AI", "model": VIDEO_MODEL, "supports_text_to_video": True, "requires_server_credentials": not configured}
