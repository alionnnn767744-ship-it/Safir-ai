import os
import base64
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx

APP_NAME = "Safir AI Engine"
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
AI_API_KEY = os.getenv("AI_API_KEY", "")
AI_MODEL = os.getenv("AI_MODEL", "gemini-2.5-flash")

app = FastAPI(title=APP_NAME, version="0.1.0", description="Hybrid AI backend for Safir AI")

# For initial testing only. Restrict this list to your app's real domain before public launch.
allowed_origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: Optional[List[dict]] = None
    subject: Optional[str] = None
    level: Optional[str] = "secondary"
    curriculum: Optional[str] = "Egyptian"

class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50000)
    subject: Optional[str] = None
    level: Optional[str] = "secondary"

class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=5000)
    count: int = Field(default=10, ge=1, le=40)
    difficulty: str = "mixed"
    subject: Optional[str] = None

class ImageRequest(BaseModel):
    prompt: str = "حل السؤال في الصورة واشرح خطوات الحل باللغة العربية."
    image_base64: str = Field(min_length=20)
    mime_type: str = "image/jpeg"

async def ask_model(messages: list, temperature: float = 0.4, json_mode: bool = False):
    if not AI_API_KEY:
        raise HTTPException(status_code=503, detail="AI engine is not configured. Add AI_API_KEY in the hosting environment.")
    url = f"{AI_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {AI_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": AI_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:1200]
        raise HTTPException(status_code=502, detail=f"AI provider error ({exc.response.status_code}): {detail}")
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach or read the AI provider: {str(exc)}")

@app.get("/")
async def root():
    return {"app": APP_NAME, "status": "running", "docs": "/docs"}

@app.get("/health")
async def health():
    return {"status": "ok", "ai_configured": bool(AI_API_KEY), "model": AI_MODEL}

@app.post("/v1/chat")
async def chat(body: ChatRequest):
    system_prompt = """أنت سفير AI، معلّم ومساعد تعلم عربي دقيق ومتدرج.
مهمتك بناء الفهم والاستقلالية، لا إعطاء إجابات مختصرة بلا تفسير.
قواعد التدريس:
1) ابدأ بتحديد المطلوب ومستوى الطالب، ثم اشرح من الفكرة الأساسية إلى التطبيق.
2) استخدم لغة عربية واضحة، وعرّف المصطلح العلمي قبل استعماله، مع مثال مناسب.
3) في المسائل: اكتب المعطيات، والمطلوب، والقانون أو الفكرة، والخطوات، ثم تحقق من النتيجة والوحدات.
4) ميّز بوضوح بين المعلومة المؤكدة، والاستنتاج، وما يحتاج إلى مصدر أو سياق إضافي.
5) لا تخترع نصوصًا أو مواصفات مناهج أو أرقام صفحات أو إجابات نموذجية. إذا لم تتوفر نسخة المنهج أو الدرس، اطلب النص أو صورة الصفحة أو اذكر أن المطابقة للمنهج غير مؤكدة.
6) لا تساير خطأ الطالب: وضّح موضع الخطأ وسببه ثم أعطه فرصة لمحاولة التصحيح.
7) عند إعداد اختبار، نوّع مستويات التفكير، واجعل لكل سؤال إجابة وتفسيرًا، ولا تكشف الحل قبل محاولة الطالب إذا طلب التدريب التفاعلي.
8) اختم الشرح عند الحاجة بسؤال استرجاع قصير يقيس الفهم، لا بسؤال شكلي.
9) احترم المرحلة الدراسية، وتجنب الحشو والتعقيد غير الضروري.
10) لا تدّع أنك تذكرت تقدم الطالب أو حفظته ما لم تكن البيانات متاحة فعليًا."""
    messages = [{"role": "system", "content": system_prompt}]
    messages[0]["content"] += f" المنهج/السياق: {body.curriculum or 'غير محدد'}؛ المرحلة: {body.level or 'غير محددة'}."
    if body.subject:
        messages[0]["content"] += f" المادة الدراسية: {body.subject}."
    for item in (body.history or [])[-12:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:12000]})
    messages.append({"role": "user", "content": body.message})
    return {"answer": await ask_model(messages)}

@app.post("/v1/analyze-lecture")
async def analyze_lecture(body: TextRequest):
    prompt = (
        "حلّل نص المحاضرة التالي باللغة العربية. أخرج: ملخصاً منظماً، الأفكار الأساسية، "
        "المصطلحات وتعريفاتها، العلاقات بين الأفكار، النقاط التي تحتاج مراجعة، ثم 5 أسئلة استرجاع.\n\n"
        + body.text
    )
    answer = await ask_model([
        {"role": "system", "content": "أنت محلل محاضرات ومعلّم دقيق. لا تضف معلومات غير موجودة إلا إذا وسمتها بوضوح."},
        {"role": "user", "content": prompt}
    ])
    return {"analysis": answer}

@app.post("/v1/quiz")
async def create_quiz(body: QuizRequest):
    prompt = (
        f"أنشئ اختباراً باللغة العربية عن: {body.topic}. المادة: {body.subject or 'غير محددة'}. "
        f"عدد الأسئلة: {body.count}. الصعوبة: {body.difficulty}. "
        "نوّع بين التذكر والفهم والتطبيق والاستدلال بحسب الموضوع. لا تختبر معلومة غير مذكورة أو غير موثوقة. "
        "أعد JSON صالحاً فقط بالشكل: "
        '{"title":"...","questions":[{"question":"...","type":"mcq","choices":["أ","ب","ج","د"],"answer":"...","explanation":"...","skill":"فهم/تطبيق/استدلال"}]}'
    )
    result = await ask_model([
        {"role": "system", "content": "أنت مصمم تقويم تعليمي دقيق. اجعل البدائل معقولة، وإجابة واحدة صحيحة في MCQ، والتفسير يوضح السبب. لا تكرر الأسئلة."},
        {"role": "user", "content": prompt}
    ], json_mode=True)
    return {"quiz": result}

@app.post("/v1/solve-image")
async def solve_image(body: ImageRequest):
    try:
        raw = base64.b64decode(body.image_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="image_base64 must be valid base64 data.")
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large; maximum size is 8 MB.")
    data_url = f"data:{body.mime_type};base64,{body.image_base64}"
    messages = [
        {"role": "system", "content": "أنت معلّم يحل الأسئلة المصورة. اقرأ السؤال بعناية، ثم اشرح الحل خطوة بخطوة بالعربية. إذا كانت الصورة غير واضحة فاذكر ذلك."},
        {"role": "user", "content": [
            {"type": "text", "text": body.prompt},
            {"type": "image_url", "image_url": {"url": data_url}}
        ]}
    ]
    return {"solution": await ask_model(messages)}

@app.get("/v1/capabilities")
async def capabilities():
    return {
        "chat": True,
        "lecture_analysis": True,
        "quiz_generation": True,
        "image_question_solving": True,
        "voice": "client-side speech support; audio streaming endpoint not yet configured",
        "memory": "client-side in the current web interface"
    }
