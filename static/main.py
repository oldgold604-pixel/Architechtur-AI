"""CodeArchitect AI — Production FastAPI Backend for Render Deployment."""
import os
from pathlib import Path
from typing import Any, List, Optional

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="CodeArchitect AI Studio", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    contents: List[dict]
    system_prompt: str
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


def _contents_to_openai_messages(contents: List[dict], system_prompt: str) -> List[dict]:
    msgs = [{"role": "system", "content": system_prompt}]
    for c in contents:
        role = "assistant" if c.get("role") == "model" else "user"
        parts = c.get("parts") or []
        txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
        msgs.append({"role": role, "content": txt or "Analyze request."})
    return msgs


async def _call_gemini(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str) -> Optional[dict]:
    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "generationConfig": {"temperature": 0.45, "maxOutputTokens": 65536},
        }
        try:
            r = await client.post(url, json=payload)
            if r.status_code == 200:
                txt, fin = _extract_gemini_text(r.json())
                if txt:
                    return {"text": txt, "finishReason": fin, "provider": f"Cloud Gemini ({model})", "isLocal": False}
        except Exception:
            continue
    return None


async def _call_groq(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str) -> Optional[dict]:
    msgs = _contents_to_openai_messages(contents, sys_prompt)
    try:
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": "llama-3.3-70b-versatile", "messages": msgs, "max_tokens": 16000, "temperature": 0.4},
        )
        if r.status_code == 200:
            data = r.json()
            ch = (data.get("choices") or [{}])[0]
            txt = (ch.get("message") or {}).get("content") or ""
            if txt:
                fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                return {"text": txt, "finishReason": fin, "provider": "Cloud Groq (Llama-3.3-70B)", "isLocal": False}
    except Exception:
        pass
    return None


async def _call_openrouter(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, engine: str) -> Optional[dict]:
    model = "anthropic/claude-sonnet-4" if engine == "claude" else "deepseek/deepseek-chat"
    msgs = _contents_to_openai_messages(contents, sys_prompt)
    try:
        r = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": msgs, "max_tokens": 32000, "temperature": 0.4},
        )
        if r.status_code == 200:
            data = r.json()
            ch = (data.get("choices") or [{}])[0]
            txt = (ch.get("message") or {}).get("content") or ""
            if txt:
                fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                return {"text": txt, "finishReason": fin, "provider": f"Cloud OpenRouter ({model})", "isLocal": False}
    except Exception:
        pass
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

    async with httpx.AsyncClient(timeout=60.0) as client:
        # Respect explicit engine selection first
        if req.engine == "groq" and q_key:
            res = await _call_groq(client, q_key, req.contents, req.system_prompt)
            if res:
                return res
        if req.engine in ("deepseek", "claude") and o_key:
            res = await _call_openrouter(client, o_key, req.contents, req.system_prompt, req.engine)
            if res:
                return res
        if req.engine == "gemini" and g_key:
            res = await _call_gemini(client, g_key, req.contents, req.system_prompt)
            if res:
                return res

        # Auto cascade: Gemini -> Groq -> OpenRouter
        if g_key:
            res = await _call_gemini(client, g_key, req.contents, req.system_prompt)
            if res:
                return res
        if q_key:
            res = await _call_groq(client, q_key, req.contents, req.system_prompt)
            if res:
                return res
        if o_key:
            res = await _call_openrouter(client, o_key, req.contents, req.system_prompt, req.engine)
            if res:
                return res

    return JSONResponse(
        status_code=503,
        content={"error": "No active Cloud API key configured on server or client."},
    )


@app.get("/manifest.json")
async def manifest():
    return {
        "name": "CodeArchitect AI Studio",
        "short_name": "CodeAI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#060913",
        "theme_color": "#060913",
        "description": "Principal Software Architect Studio by SHAIKH SHAHBAZ",
    }


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
