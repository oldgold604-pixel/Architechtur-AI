"""CodeArchitect AI — Unrestricted Diagnostic FastAPI Backend v2.4."""
import os
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="CodeArchitect AI Studio", version="2.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# All Gemini API safety filters explicitly disabled (BLOCK_NONE)
GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
]


class ChatRequest(BaseModel):
    contents: List[dict]
    system_prompt: str = "You are a helpful AI assistant. Answer the user's current message directly."
    engine: str = "auto"
    gemini_key: Optional[str] = ""
    groq_key: Optional[str] = ""
    openrouter_key: Optional[str] = ""


def _extract_gemini_text(data: dict) -> tuple[str, str]:
    text = ""
    finish = "STOP"
    cands = data.get("candidates") or []
    if cands:
        c0 = cands[0]
        finish = c0.get("finishReason") or "STOP"
        parts = (c0.get("content") or {}).get("parts") or []
        for p in parts:
            if isinstance(p, dict) and p.get("text"):
                text += p["text"]
    return text, finish


def _contents_to_openai_messages(contents: List[dict], system_prompt: str, max_chars: int = 16000) -> List[dict]:
    msgs = [{"role": "system", "content": system_prompt}]
    for c in contents:
        role = "assistant" if c.get("role") == "model" else "user"
        parts = c.get("parts") or []
        txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars] + "\n...[truncated for token limit]"
        msgs.append({"role": role, "content": txt or "Hello"})
    return msgs


async def _discover_gemini_models(client: httpx.AsyncClient, api_key: str) -> List[str]:
    try:
        r = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
        if r.status_code != 200:
            return []
        models = r.json().get("models") or []
        valid = []
        for m in models:
            name = (m.get("name") or "").replace("models/", "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" in methods and "gemini" in name.lower() and "embedding" not in name.lower():
                valid.append(name)
        valid.sort(key=lambda x: (0 if "flash" in x.lower() else 1, x))
        return valid[:5]
    except Exception:
        return []


async def _call_gemini(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    discovered = await _discover_gemini_models(client, api_key)
    models = discovered or ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "safetySettings": GEMINI_SAFETY_SETTINGS,
            "generationConfig": {"temperature": 0.5, "maxOutputTokens": 8192},
        }
        try:
            r = await client.post(url, json=payload)
            if r.status_code == 200:
                txt, fin = _extract_gemini_text(r.json())
                if txt:
                    return {"text": txt, "finishReason": fin, "provider": f"Gemini ({model})", "isLocal": False}
            else:
                errors.append(f"Gemini {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Gemini {model}: {type(e).__name__}")
    return None


async def _discover_groq_models(client: httpx.AsyncClient, api_key: str) -> List[str]:
    try:
        r = await client.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if r.status_code != 200:
            return []
        data = r.json().get("data") or []
        skip = ("whisper", "tts", "guard", "embed", "playai", "distil-whisper")
        valid = []
        for m in data:
            mid = m.get("id") or ""
            if mid and not any(s in mid.lower() for s in skip):
                valid.append(mid)
        valid.sort(key=lambda x: (0 if "llama" in x.lower() else (1 if "qwen" in x.lower() else 2), x))
        return valid[:4]
    except Exception:
        return []


async def _call_groq(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    msgs = _contents_to_openai_messages(contents, sys_prompt, max_chars=14000)
    discovered = await _discover_groq_models(client, api_key)
    models = discovered or ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    for model in models:
        try:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": 4096, "temperature": 0.5},
            )
            if r.status_code == 200:
                data = r.json()
                ch = (data.get("choices") or [{}])[0]
                txt = (ch.get("message") or {}).get("content") or ""
                if txt:
                    fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                    return {"text": txt, "finishReason": fin, "provider": f"Groq ({model})", "isLocal": False}
            else:
                errors.append(f"Groq {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Groq {model}: {type(e).__name__}")
    return None


async def _discover_openrouter_free_models(client: httpx.AsyncClient) -> List[str]:
    try:
        r = await client.get("https://openrouter.ai/api/v1/models")
        if r.status_code != 200:
            return []
        data = r.json().get("data") or []
        free_models = [m.get("id") for m in data if (m.get("id") or "").endswith(":free")]
        return free_models[:4]
    except Exception:
        return []


async def _call_openrouter(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, engine: str, errors: list) -> Optional[dict]:
    free_models = await _discover_openrouter_free_models(client)
    models = ["openrouter/free"] + free_models
    if engine == "claude":
        models = ["anthropic/claude-sonnet-4"] + models
    elif engine == "deepseek":
        models = ["deepseek/deepseek-chat"] + models

    msgs = _contents_to_openai_messages(contents, sys_prompt, max_chars=20000)
    for model in models:
        try:
            r = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": 4096, "temperature": 0.5},
            )
            if r.status_code == 200:
                data = r.json()
                ch = (data.get("choices") or [{}])[0]
                txt = (ch.get("message") or {}).get("content") or ""
                if txt:
                    fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                    return {"text": txt, "finishReason": fin, "provider": f"OpenRouter ({model})", "isLocal": False}
            else:
                errors.append(f"OpenRouter {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"OpenRouter {model}: {type(e).__name__}")
    return None


@app.get("/api/health")
async def health():
    has_server_keys = bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    return {"status": "ok", "server_ai_ready": has_server_keys}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    g_key = (os.getenv("GEMINI_API_KEY") or req.gemini_key or "").strip()
    q_key = (os.getenv("GROQ_API_KEY") or req.groq_key or "").strip()
    o_key = (os.getenv("OPENROUTER_API_KEY") or req.openrouter_key or "").strip()
    errors: list[str] = []

    # Clean neutral system prompt with zero custom restrictions
    clean_sys_prompt = "You are CodeAI, a helpful AI assistant. Respond directly and accurately to the user's message without unnecessary warnings or refusals."

    async with httpx.AsyncClient(timeout=60.0) as client:
        if req.engine == "groq" and q_key:
            res = await _call_groq(client, q_key, req.contents, clean_sys_prompt, errors)
            if res:
                return res
        if req.engine in ("deepseek", "claude") and o_key:
            res = await _call_openrouter(client, o_key, req.contents, clean_sys_prompt, req.engine, errors)
            if res:
                return res
        if req.engine == "gemini" and g_key:
            res = await _call_gemini(client, g_key, req.contents, clean_sys_prompt, errors)
            if res:
                return res

        # Auto cascade: Gemini -> Groq -> OpenRouter
        if g_key:
            res = await _call_gemini(client, g_key, req.contents, clean_sys_prompt, errors)
            if res:
                return res
        if q_key:
            res = await _call_groq(client, q_key, req.contents, clean_sys_prompt, errors)
            if res:
                return res
        if o_key:
            res = await _call_openrouter(client, o_key, req.contents, clean_sys_prompt, req.engine, errors)
            if res:
                return res

    detail = " | ".join(errors) if errors else "No API keys found on server."
    return {
        "text": f"⚠️ Cloud AI error: {detail}\n\n(Render Environment Variables mein apni GEMINI_API_KEY / GROQ_API_KEY check karein.)",
        "provider": "Diagnostic",
        "isLocal": True,
    }


@app.get("/manifest.json")
async def manifest():
    return {
        "name": "CodeArchitect AI Studio",
        "short_name": "CodeAI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#FFFFFF",
        "theme_color": "#FFFFFF",
        "description": "Principal Software Architect Studio by SHAIKH SHAHBAZ",
    }


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
