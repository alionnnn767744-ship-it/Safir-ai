import os
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
IMAGE_API_KEY = os.getenv("IMAGE_API_KEY", "")
IMAGE_BASE_URL = os.getenv("IMAGE_BASE_URL", "https://api.openai.com/v1").rstrip("/")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gpt-image-2.6-sunburst")

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    size: str = "1024x1024"
    quality: str = "high"
    n: int = Field(default=1, ge=1, le=2)

@router.post("/v1/generate-image")
async def generate_image(body: ImageGenerationRequest):
    if not IMAGE_API_KEY:
        raise HTTPException(status_code=503, detail="Image generation needs IMAGE_API_KEY, IMAGE_BASE_URL and IMAGE_MODEL configured on the server.")
    headers = {"Authorization": f"Bearer {IMAGE_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": IMAGE_MODEL, "prompt": body.prompt, "size": body.size, "quality": body.quality, "n": body.n, "complexity": "high", "output_format": "png"}
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(f"{IMAGE_BASE_URL}/images/generations", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Image provider error ({exc.response.status_code}): {exc.response.text[:1000]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach image provider: {str(exc)}")
    images = []
    for item in data.get("data", []):
        if item.get("b64_json"):
            images.append({"mime_type": "image/png", "image_base64": item["b64_json"]})
        elif item.get("url"):
            images.append({"url": item["url"]})
    if not images:
        raise HTTPException(status_code=502, detail="Image provider returned no usable image.")
    return {"images": images, "model": IMAGE_MODEL}


class ImageEditRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    image_base64: str = Field(min_length=100, max_length=20000000)
    mime_type: str = "image/png"
    mask_base64: str = Field(default="", max_length=20000000)
    mask_mime_type: str = "image/png"
    quality: str = "high"

@router.post("/v1/edit-image")
async def edit_image(body: ImageEditRequest):
    if not IMAGE_API_KEY:
        raise HTTPException(status_code=503, detail="Image editing is not configured. Add IMAGE_API_KEY on the server.")
    if body.mime_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=400, detail="Supported image formats: PNG, JPEG, WebP.")
    image_url = f"data:{body.mime_type};base64,{body.image_base64}"
    payload = {
        "model": IMAGE_MODEL,
        "images": [{"image_url": image_url}],
        "prompt": body.prompt,
        "quality": body.quality,
        "complexity": "high",
        "output_format": "png",
        "n": 1
    }
    if body.mask_base64:
        payload["mask"] = {"image_url": f"data:{body.mask_mime_type};base64,{body.mask_base64}"}
    headers = {"Authorization": f"Bearer {IMAGE_API_KEY}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(f"{IMAGE_BASE_URL}/images/edits", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Image edit provider error ({exc.response.status_code}): {exc.response.text[:1200]}")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not complete image edit: {str(exc)}")
    outputs = []
    for item in data.get("data", []):
        if item.get("b64_json"):
            outputs.append({"mime_type": "image/png", "image_base64": item["b64_json"]})
        elif item.get("url"):
            outputs.append({"url": item["url"]})
    if not outputs:
        raise HTTPException(status_code=502, detail="Image provider returned no edited image.")
    return {"images": outputs, "model": IMAGE_MODEL}
