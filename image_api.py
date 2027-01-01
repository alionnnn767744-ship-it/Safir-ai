import os
import base64
import io
import httpx
from PIL import Image
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
AI_API_KEY = os.getenv("AI_API_KEY", "")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_IMAGE_MODEL = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
CLOUDFLARE_IMAGE_QUALITY_MODEL = os.getenv("CLOUDFLARE_IMAGE_QUALITY_MODEL", "@cf/black-forest-labs/flux-2-dev")
CLOUDFLARE_IMAGE_URL = "https://api.cloudflare.com/client/v4/accounts/{}/ai/run/{}"
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-nano-banana-3")
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    size: str = "2K"
    aspect_ratio: str = "1:1"
    quality: str = "fast"
    count: int = Field(default=1, ge=1, le=4)

class ImageEditRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    image_base64: str = Field(min_length=100, max_length=20000000)
    mime_type: str = "image/png"
    quality: str = "fast"

def require_image_key():
    if not AI_API_KEY:
        raise HTTPException(status_code=503, detail="Image generation is unavailable because the main AI key is not configured.")

def cloudflare_dimensions(size: str, aspect_ratio: str):
    # FLUX.2 Klein 4B supports dimensions up to 1920px.
    max_side = {"1K": 1024, "2K": 1536, "4K": 1920}.get(size)
    if not max_side:
        raise HTTPException(status_code=400, detail="اختر جودة 1K أو 2K أو أعلى دقة متاحة (1920 بكسل).")
    ratios = {"1:1": (1, 1), "16:9": (16, 9), "9:16": (9, 16), "4:3": (4, 3), "3:4": (3, 4)}
    rw, rh = ratios[aspect_ratio]
    if rw >= rh:
        width = max_side
        height = max(256, int(round(width * rh / rw / 64) * 64))
    else:
        height = max_side
        width = max(256, int(round(height * rw / rh / 64) * 64))
    return min(width, 1920), min(height, 1920)


def prepare_reference_image(image_base64: str, mime_type: str):
    if mime_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=400, detail="الصيغ المدعومة: PNG وJPEG وWebP.")
    try:
        raw = base64.b64decode(image_base64, validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            source.load()
            source.thumbnail((511, 511))
            converted = source.convert("RGB")
            output = io.BytesIO()
            converted.save(output, format="JPEG", quality=90)
            return output.getvalue()
    except Exception:
        raise HTTPException(status_code=400, detail="تعذر قراءة الصورة المرفوعة. جرّب صورة PNG أو JPEG أو WebP صالحة.")


async def run_cloudflare_image(prompt: str, image_base64: str = "", mime_type: str = "", size: str = "2K", aspect_ratio: str = "1:1", quality: str = "fast"):
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise HTTPException(status_code=503, detail="لم يتم ربط حساب Cloudflare بعد. أضف CLOUDFLARE_ACCOUNT_ID وCLOUDFLARE_API_TOKEN إلى أسرار الخادم.")
    width, height = cloudflare_dimensions(size, aspect_ratio)
    # This model requires multipart/form-data even for text-only generation.
    files = [
        ("prompt", (None, prompt)),
        ("width", (None, str(width))),
        ("height", (None, str(height))),
    ]
    if image_base64:
        reference = prepare_reference_image(image_base64, mime_type)
        files.append(("input_image_0", ("reference.jpg", reference, "image/jpeg")))
    selected_model = CLOUDFLARE_IMAGE_QUALITY_MODEL if quality == "high" else CLOUDFLARE_IMAGE_MODEL
    if quality == "high":
        files.append(("steps", (None, "25")))
    url = CLOUDFLARE_IMAGE_URL.format(CLOUDFLARE_ACCOUNT_ID, selected_model)
    headers = {"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"}
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(url, headers=headers, files=files)
            response.raise_for_status()
            image_bytes = response.content
            response_type = response.headers.get("content-type", "image/png").split(";")[0]
            if response_type == "application/octet-stream":
                response_type = "image/png"
            if response_type == "application/json":
                payload = response.json()
                result = payload.get("result", {})
                if isinstance(result, dict) and result.get("image"):
                    image_bytes = base64.b64decode(result["image"])
                    response_type = "image/png"
                else:
                    raise HTTPException(status_code=502, detail="لم يُرجع نموذج Cloudflare ملف صورة صالحاً.")
            if not image_bytes or not response_type.startswith("image/"):
                raise HTTPException(status_code=502, detail="استجابة نموذج الصور ليست صورة صالحة.")
            encoded = base64.b64encode(image_bytes).decode("ascii")
            return {"images": [{"mime_type": response_type, "image_base64": encoded}], "model": selected_model, "provider": "Cloudflare Workers AI", "width": width, "height": height}
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            raise HTTPException(status_code=429, detail="وصل سفير AI إلى الحصة اليومية المجانية لنموذج الصور في Cloudflare. انتظر تجدد الحصة أو راجع لوحة الاستخدام.")
        if exc.response.status_code in (401, 403):
            raise HTTPException(status_code=502, detail="رفض Cloudflare بيانات الاعتماد أو صلاحيات Workers AI. تحقق من الرمز والصلاحيات.")
        raise HTTPException(status_code=502, detail=f"تعذر تشغيل نموذج الصور عبر Cloudflare ({exc.response.status_code}).")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="تعذر الاتصال بخدمة توليد الصور في Cloudflare. حاول لاحقاً.")


async def run_image_interaction(prompt: str, image_base64: str = "", mime_type: str = "", size: str = "2K", aspect_ratio: str = "1:1", quality: str = "fast"):
    if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
        return await run_cloudflare_image(prompt, image_base64, mime_type, size, aspect_ratio, quality)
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
    if body.quality not in ("fast", "high"):
        raise HTTPException(status_code=400, detail="quality must be fast or high.")
    results = []
    for _ in range(body.count):
        result = await run_image_interaction(body.prompt, size=body.size, aspect_ratio=body.aspect_ratio, quality=body.quality)
        results.extend(result.get("images", []))
    return {"images": results, "count": len(results), "quality": body.quality}

@router.post("/v1/edit-image")
async def edit_image(body: ImageEditRequest):
    if body.quality not in ("fast", "high"):
        raise HTTPException(status_code=400, detail="quality must be fast or high.")
    return await run_image_interaction(body.prompt, body.image_base64, body.mime_type, "2K", "1:1", body.quality)
