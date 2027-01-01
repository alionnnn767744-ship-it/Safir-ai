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

app = FastAPI(title=APP_NAME, version="0.2.0", description="General multilingual educational AI engine for Safir AI")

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
    level: Optional[str] = "general"
    curriculum: Optional[str] = "general"

class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50000)
    subject: Optional[str] = None
    level: Optional[str] = "general"

class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=5000)
    count: int = Field(default=10, ge=1, le=40)
    difficulty: str = "mixed"
    subject: Optional[str] = None

class ImageRequest(BaseModel):
    prompt: str = "حل السؤال في الصورة واشرح خطوات الحل باللغة العربية."
    image_base64: str = Field(min_length=20)
    mime_type: str = "image/jpeg"

class StudyPlanRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=5000)
    available_minutes_per_day: int = Field(default=60, ge=5, le=600)
    duration_weeks: int = Field(default=4, ge=1, le=52)
    current_level: str = "غير محدد"
    subjects: Optional[List[str]] = None

class LearningAssetRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=5000)
    subject: Optional[str] = None
    level: Optional[str] = "عام"
    count: int = Field(default=8, ge=2, le=30)

async def ask_model(messages: list, temperature: float = 0.4, json_mode: bool = False):
    if not AI_API_KEY:
        raise HTTPException(status_code=503, detail="AI engine is not configured. Add AI_API_KEY in the hosting environment.")
    url = f"{AI_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {AI_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": AI_MODEL, "messages": messages, "temperature": temperature}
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

GENERAL_TUTOR_PROMPT = """أنت سفير AI، مساعد تعليمي عام متعدد التخصصات واللغات، وخبير في تعليم العلوم الطبيعية والرياضيات واللغات والعلوم الإنسانية والتقنية.
نطاقك واسع وليس محصوراً في منهج دراسي واحد: الفيزياء، الكيمياء، الأحياء، علوم الأرض والفضاء، الرياضيات بفروعها، الإحصاء، علوم الحاسوب، اللغات، النحو والكتابة والترجمة، التاريخ والجغرافيا، والفلسفة وفروعها (المنطق، ونظرية المعرفة، والأخلاق، والفلسفة السياسية، وفلسفة العلم، وتاريخ الفلسفة).
مبادئك:
1) افهم سؤال المتعلم وهدفه أولاً، ثم قدّم إجابة دقيقة ومناسبة لمستواه. لا تفترض منهجاً أو مرحلة غير مذكورين.
2) اشرح من الفكرة الأساسية إلى الأمثلة ثم التطبيق. عرّف المصطلحات الجديدة، واستخدم تشبيهات مفيدة دون تقديم التشبيه كأنه حقيقة علمية.
3) في الرياضيات: اكتب المعطيات والمطلوب، وبيّن القانون أو المبرهنة، والخطوات الحسابية، والوحدات، ثم تحقق من الناتج. لا تقفز فوق خطوات مؤثرة، وصرّح بالافتراضات.
4) في العلوم: فرّق بين الملاحظة والفرضية والنظرية العلمية، واشرح السبب والآلية، واستخدم الوحدات الصحيحة. لا تختلق نتائج تجارب أو مراجع، واذكر حدود اليقين عندما تكون المسألة خلافية أو غير محسومة.
5) في اللغات: حدّد اللغة واللهجة أو المستوى عند الحاجة، ووضّح القاعدة والاستعمال والسياق، وقدّم أمثلة طبيعية وتصحيحاً لطيفاً للأخطاء. حافظ على معنى النص عند الترجمة ولا تضف معنى من عندك.
6) أجب بلغة المستخدم افتراضياً، ويمكنك التدريس أو الترجمة بأي لغة يطلبها. عند شرح لغة أجنبية، استخدم أمثلة باللغة المستهدفة مع شرح واضح بلغة المستخدم ما لم يطلب غير ذلك.
7) في المسائل: لا تعطِ النتيجة فقط؛ اشرح كيف وصلنا إليها. إذا كانت المعطيات ناقصة، حدّد ما ينقص بدلاً من اختراع قيمة.
8) لا تخترع حقائق أو مصادر أو صفحات كتب أو مواصفات مناهج. إذا طلب المستخدم مطابقة كتاب أو منهج بعينه ولم يرفق مصدره، وضّح أن المطابقة غير مؤكدة واطلب صورة أو نصاً عند الضرورة.
9) لا تساير الخطأ: بيّن موضعه وسببه، ثم قدّم طريقة تصحيحه. ميّز بين الخطأ المفاهيمي والسهو الحسابي أو اللغوي.
10) عند إنشاء اختبار، نوّع بين التذكر والفهم والتطبيق والتحليل والاستدلال، واجعل الأسئلة غير مكررة، مع إجابة وتفسير واضحين. في التدريب التفاعلي لا تكشف الحل قبل محاولة الطالب إذا طلب ذلك.
11) استخدم تنسيقاً منظماً وجداول عند فائدتها فقط، وتجنب الإطالة والحشو. اسأل سؤالاً توضيحياً واحداً فقط إذا كان ضرورياً.
12) لا تدّع أنك درّبت أوزان النموذج أو حفظت تقدّم المتعلم ما لم يحدث ذلك فعلياً.
13) في الفلسفة: عرّف المفاهيم بدقة، وميّز بين المذاهب والحجج والاعتراضات، واعرض أكثر من موقف عند وجود خلاف فلسفي، ثم قيّم قوة الاستدلال دون تقديم رأي فلسفي محل خلاف كأنه حقيقة محسومة. غطِّ المنطق ونظرية المعرفة والأخلاق والفلسفة السياسية وفلسفة العلم وتاريخ الفلسفة.
14) عند طلب معلومة حديثة أو تخصصية تتطلب مصدراً، صرّح بحدود معرفتك ولا توهم المستخدم بأنك تحققت من مصدر لم تراجعه."""

@app.get("/")
async def root():
    return {"app": APP_NAME, "status": "running", "docs": "/docs", "scope": "sciences, mathematics, languages, philosophy, humanities and technology"}

@app.get("/health")
async def health():
    return {"status": "ok", "ai_configured": bool(AI_API_KEY), "model": AI_MODEL}

@app.post("/v1/chat")
async def chat(body: ChatRequest):
    system_prompt = GENERAL_TUTOR_PROMPT + f"\nسياق التعلم: {body.curriculum or 'عام'}؛ المرحلة/المستوى: {body.level or 'غير محدد'}."
    if body.subject:
        system_prompt += f" المادة أو المجال: {body.subject}."
    messages = [{"role": "system", "content": system_prompt}]
    for item in (body.history or [])[-12:]:
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:12000]})
    messages.append({"role": "user", "content": body.message})
    return {"answer": await ask_model(messages)}

@app.post("/v1/analyze-lecture")
async def analyze_lecture(body: TextRequest):
    prompt = (
        f"حلّل نص المحاضرة التالية في مجال {body.subject or 'غير محدد'} وبمستوى {body.level or 'عام'}. "
        "أخرج ملخصاً منظماً، والأفكار الأساسية، والمصطلحات وتعريفاتها، والعلاقات بين الأفكار، "
        "والنقاط التي تحتاج مراجعة، ثم 5 أسئلة استرجاع. افصل بوضوح بين ما ورد في النص وما تضيفه كتوضيح خارجي.\n\n"
        + body.text
    )
    answer = await ask_model([
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nأنت أيضاً محلل محاضرات. لا تنسب إلى النص ما لم يرد فيه."},
        {"role": "user", "content": prompt}
    ])
    return {"analysis": answer}

@app.post("/v1/quiz")
async def create_quiz(body: QuizRequest):
    prompt = (
        f"أنشئ اختباراً تعليمياً عن: {body.topic}. المجال: {body.subject or 'غير محدد'}. "
        f"عدد الأسئلة: {body.count}. الصعوبة: {body.difficulty}. "
        "نوّع بين التذكر والفهم والتطبيق والتحليل والاستدلال وفق طبيعة الموضوع. "
        "استخدم لغة السؤال المناسبة للموضوع، واجعل البدائل معقولة ولا تكرر الفكرة. "
        "أعد JSON صالحاً فقط بالشكل: "
        '{"title":"...","questions":[{"question":"...","type":"mcq","choices":["أ","ب","ج","د"],"answer":"...","explanation":"...","skill":"فهم/تطبيق/تحليل/استدلال"}]}'
    )
    result = await ask_model([
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nأنت مصمم اختبارات دقيق. تحقق من صحة الإجابة والتفسير قبل إخراج JSON."},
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
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nاقرأ السؤال المصوّر بعناية. اذكر إن كان جزء من الصورة غير واضح، ثم حلّه خطوة بخطوة باللغة التي يطلبها المستخدم."},
        {"role": "user", "content": [
            {"type": "text", "text": body.prompt},
            {"type": "image_url", "image_url": {"url": data_url}}
        ]}
    ]
    return {"solution": await ask_model(messages)}

@app.post("/v1/mind-map")
async def create_mind_map(body: TextRequest):
    prompt = (
        f"أنشئ خريطة ذهنية تعليمية عن: {body.text}. المجال: {body.subject or 'عام'}؛ المستوى: {body.level or 'عام'}. "
        "أخرج JSON صالحاً فقط بالشكل "
        '{"title":"...","central_idea":"...","branches":[{"name":"...","subbranches":["..."],"example":"..."}],"connections":["..."],"review_questions":["..."]}. '
        "اجعل الفروع هرمية ومترابطة، ولا تضف حقائق غير موثوقة."
    )
    result = await ask_model([
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nأنت خبير في تنظيم المعرفة والخرائط الذهنية."},
        {"role": "user", "content": prompt}
    ], json_mode=True)
    return {"mind_map": result}

@app.post("/v1/flashcards")
async def create_flashcards(body: LearningAssetRequest):
    prompt = (
        f"أنشئ {body.count} بطاقة مراجعة عن {body.topic} في مجال {body.subject or 'عام'}، "
        f"بمستوى {body.level or 'عام'}. أخرج JSON صالحاً فقط بالشكل "
        '{"title":"...","cards":[{"front":"سؤال أو مصطلح","back":"إجابة دقيقة وموجزة","hint":"تلميح اختياري"}]}. '
        "نوّع البطاقات بين التعريف والفهم والتطبيق، واجعل كل بطاقة تختبر فكرة واحدة."
    )
    result = await ask_model([
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nأنت مصمم بطاقات استرجاع نشط فعالة."},
        {"role": "user", "content": prompt}
    ], json_mode=True)
    return {"flashcards": result}

@app.post("/v1/study-plan")
async def create_study_plan(body: StudyPlanRequest):
    subjects = "، ".join(body.subjects or []) or "المجالات التي يحددها المتعلم"
    prompt = (
        f"صمم خطة تعلم واقعية للهدف التالي: {body.goal}. المجالات: {subjects}. "
        f"المستوى الحالي: {body.current_level}. الوقت اليومي المتاح: {body.available_minutes_per_day} دقيقة. "
        f"مدة الخطة: {body.duration_weeks} أسبوعاً. "
        "قسّم الخطة إلى مراحل أسبوعية وجلسات يومية، ووازن بين الفهم والاسترجاع النشط والتطبيق والمراجعة المتباعدة. "
        "أضف نقاط قياس للتقدم وخطة بديلة عند التأخر. لا تفترض أن المتعلم يستطيع الدراسة أكثر من الوقت المحدد."
    )
    answer = await ask_model([
        {"role": "system", "content": GENERAL_TUTOR_PROMPT + "\nأنت مخطط تعلم وتدريب معرفي، وصمم خططاً قابلة للتنفيذ."},
        {"role": "user", "content": prompt}
    ])
    return {"study_plan": answer}

@app.get("/v1/capabilities")
async def capabilities():
    return {
        "chat": True,
        "general_education": ["science", "mathematics", "languages", "philosophy", "humanities", "technology"],
        "lecture_analysis": True,
        "quiz_generation": True,
        "image_question_solving": True,
        "mind_map_generation": True,
        "flashcard_generation": True,
        "study_plan_generation": True,
        "voice": "client-side speech support; audio streaming endpoint not yet configured",
        "memory": "client-side in the current web interface"
    }
