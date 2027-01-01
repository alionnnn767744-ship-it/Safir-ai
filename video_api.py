import os
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
AI_API_KEY = os.getenv("AI_API_KEY", "")
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "gemini-omni-1.2-flash")
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=8, max_length=4000)
    duration_seconds: int = Field(default=8, ge=3, le=15)
    aspect_ratio: str = "16:9"
    resolution: str = "720p"

def require_video_key():
    if not AI_API_KEY:
        raise HTTPException(status_code=503, detail="Video generation is unavailable because the main AI key is not configured.")

@router.post("/v1/videos")
async def create_video(body: VideoRequest):
    require_video_key()
    if body.aspect_ratio not in ("16:9", "9:16"):
        raise HTTPException(status_code=400, detail="aspect_ratio must be 16:9 or 9:16.")
    if body.resolution not in ("360p", "720p", "1080p", "4k"):
        raise HTTPException(status_code=400, detail="Unsupported video resolution.")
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
    headers = {"x-goog-api-key": AI_API_KEY, "Content-Type": "application/json", "Api-Revision": "2026-05-20"}
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(INTERACTIONS_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            try:
                provider_error = exc.response.json()
                provider_message = str(provider_error.get("error", {}).get("message", ""))
            except (ValueError, AttributeError):
                provider_message = ""
            if "Free Tier" in provider_message or "limit: 0" in provider_message:
                raise HTTPException(status_code=429, detail="التوليد غير متاح حالياً ضمن حصة Gemini المجانية لهذا النموذج (الحصة المتاحة صفر). لم يتم إنشاء الفيديو. يلزم تفعيل حصة مدفوعة لدى المزوّد أو ربط خدمة توليد أخرى قبل المحاولة مجدداً.")
            raise HTTPException(status_code=429, detail="وصل مزوّد الفيديو إلى حدّ الطلبات مؤقتاً. انتظر تجدد الحصة أو تحقق من حدود الاستخدام لدى المزوّد.")
        raise HTTPException(status_code=502, detail=f"Video provider error ({exc.response.status_code}): {exc.response.text[:1200]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not start video generation: {str(exc)}")
    return {"id": data.get("id"), "status": data.get("status", "in_progress"), "model": VIDEO_MODEL}

@router.get("/v1/videos/{interaction_id}")
async def get_video(interaction_id: str):
    require_video_key()
    if not interaction_id or len(interaction_id) > 256 or "/" in interaction_id:
        raise HTTPException(status_code=400, detail="Invalid video interaction id.")
    headers = {"x-goog-api-key": AI_API_KEY, "Api-Revision": "2026-05-20"}
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.get(f"{INTERACTIONS_URL}/{interaction_id}", headers=headers)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Video status error ({exc.response.status_code}): {exc.response.text[:1200]}")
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
    return {"available": bool(AI_API_KEY), "provider": "Google Gemini Interactions API", "model": VIDEO_MODEL, "supports_text_to_video": True, "requires_server_credentials": not bool(AI_API_KEY)}
