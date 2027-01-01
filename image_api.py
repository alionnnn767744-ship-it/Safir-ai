import os
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
AI_API_KEY = os.getenv("AI_API_KEY", "")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-nano-banana-3")
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    size: str = "2K"
    aspect_ratio: str = "1:1"

class ImageEditRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    image_base64: str = Field(min_length=100, max_length=20000000)
    mime_type: str = "image/png"

def require_image_key():
    if not AI_API_KEY:
        raise HTTPException(status_code=503, detail="Image generation is unavailable because the main AI key is not configured.")

async def run_image_interaction(prompt: str, image_base64: str = "", mime_type: str = "", size: str = "2K", aspect_ratio: str = "1:1"):
    require_image_key()
    if size not in ("1K", "2K", "4K"):
        raise HTTPException(status_code=400, detail="Image size must be 1K, 2K or 4K.")
    if aspect_ratio not in ("1:1", "16:9", "9:16", "4:3", "3:4"):
        raise HTTPException(status_code=400, detail="Unsupported aspect ratio.")
    inputs = [{"type": "text", "text": prompt}]
    if image_base64:
        if mime_type not in ("image/png", "image/jpeg", "image/webp"):
            raise HTTPException(status_code=400, detail="Supported input formats: PNG, JPEG, WebP.")
        inputs.append({"type": "image", "data": image_base64, "mime_type": mime_type})
    payload = {
        "model": IMAGE_MODEL,
        "input": inputs,
        "response_format": {"type": "image", "mime_type": "image/png", "aspect_ratio": aspect_ratio, "image_size": size}
    }
    headers = {"x-goog-api-key": AI_API_KEY, "Content-Type": "application/json", "Api-Revision": "2026-05-20"}
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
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
                raise HTTPException(status_code=429, detail="التوليد غير متاح حالياً ضمن حصة Gemini المجانية لهذا النموذج (الحصة المتاحة صفر). لم يتم إنشاء الصورة. يلزم تفعيل حصة مدفوعة لدى المزوّد أو ربط خدمة توليد أخرى قبل المحاولة مجدداً.")
            raise HTTPException(status_code=429, detail="وصل مزوّد الصور إلى حدّ الطلبات مؤقتاً. انتظر تجدد الحصة أو تحقق من حدود الاستخدام لدى المزوّد.")
        raise HTTPException(status_code=502, detail=f"Image provider error ({exc.response.status_code}): {exc.response.text[:1200]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not complete image request: {str(exc)}")
    outputs = []
    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            for item in step.get("content", []):
                if item.get("type") == "image" and item.get("data"):
                    outputs.append({"mime_type": item.get("mime_type", "image/png"), "image_base64": item["data"]})
    if not outputs:
        raise HTTPException(status_code=502, detail="Image model returned no image. Check model access and try a clearer prompt.")
    return {"images": outputs, "model": IMAGE_MODEL, "interaction_id": data.get("id")}

@router.post("/v1/generate-image")
async def generate_image(body: ImageGenerationRequest):
    return await run_image_interaction(body.prompt, size=body.size, aspect_ratio=body.aspect_ratio)

@router.post("/v1/edit-image")
async def edit_image(body: ImageEditRequest):
    return await run_image_interaction(body.prompt, body.image_base64, body.mime_type, "2K", "1:1")
