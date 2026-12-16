"""CodeArchitect AI — Production FastAPI Backend v3.0 (7-Engine Smart Coding Router)."""
import os
import re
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

app = FastAPI(title="CodeArchitect AI Studio", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
]


class ChatRequest(BaseModel):
    contents: List[dict]
    system_prompt: str = "You are CodeAI, a Principal Software Architect and helpful AI assistant."
    engine: str = "auto"
    mode: Optional[str] = ""
    gemini_key: Optional[str] = ""
    groq_key: Optional[str] = ""
    mistral_key: Optional[str] = ""
    nvidia_key: Optional[str] = ""
    deepseek_key: Optional[str] = ""
    anthropic_key: Optional[str] = ""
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


def _contents_to_openai_messages(contents: List[dict], system_prompt: str, max_chars: int = 22000) -> List[dict]:
    msgs = [{"role": "system", "content": system_prompt}]
    for c in contents:
        role = "assistant" if c.get("role") == "model" else "user"
        parts = c.get("parts") or []
        txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars] + "\n...[truncated for token limit]"
        msgs.append({"role": role, "content": txt or "Hello"})
    return msgs


def _has_inline_media(contents: List[dict]) -> bool:
    for c in contents:
        for p in (c.get("parts") or []):
            if isinstance(p, dict) and p.get("inlineData"):
                return True
    return False


def _is_coding_request(contents: List[dict], mode: str) -> bool:
    if (mode or "").lower() in ("canvas", "deep_research"):
        return True
    last_text = ""
    for c in reversed(contents):
        if c.get("role") == "user":
            last_text = " ".join(p.get("text", "") for p in (c.get("parts") or []) if isinstance(p, dict))
            break
    coding_rx = re.compile(
        r"\b(code|coding|html|css|js|javascript|typescript|python|fastapi|flask|mql5|mq5|mt5|ea|script|app|website|web|api|sql|react|tailwind|debug|bug|error|fix|function|class|bot|json|yaml|deploy)\b",
        re.IGNORECASE,
    )
    return bool(coding_rx.search(last_text))


# 1. Google Gemini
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
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 8192},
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


# 2. Mistral AI / Codestral (Supports both codestral.mistral.ai and api.mistral.ai)
async def _call_mistral(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    msgs = _contents_to_openai_messages(contents, sys_prompt, max_chars=24000)
    endpoints = [
        ("https://codestral.mistral.ai/v1/chat/completions", "codestral-latest"),
        ("https://api.mistral.ai/v1/chat/completions", "codestral-latest"),
        ("https://api.mistral.ai/v1/chat/completions", "mistral-large-latest"),
    ]
    for url, model in endpoints:
        try:
            r = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": 8192, "temperature": 0.3},
            )
            if r.status_code == 200:
                data = r.json()
                ch = (data.get("choices") or [{}])[0]
                txt = (ch.get("message") or {}).get("content") or ""
                if txt:
                    fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                    return {"text": txt, "finishReason": fin, "provider": f"Mistral ({model})", "isLocal": False}
            else:
                errors.append(f"Mistral {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Mistral {model}: {type(e).__name__}")
    return None


# 3. NVIDIA NIM (Qwen3-Coder / DeepSeek / Llama)
async def _call_nvidia(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    msgs = _contents_to_openai_messages(contents, sys_prompt, max_chars=24000)
    models = [
        "qwen/qwen3-coder-480b-a35b-instruct",
        "qwen/qwen2.5-coder-32b-instruct",
        "deepseek-ai/deepseek-v3.2",
        "meta/llama-3.3-70b-instruct",
    ]
    for model in models:
        try:
            r = await client.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": 8192, "temperature": 0.3},
            )
            if r.status_code == 200:
                data = r.json()
                ch = (data.get("choices") or [{}])[0]
                txt = (ch.get("message") or {}).get("content") or ""
                if txt:
                    fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                    short_name = model.split("/")[-1]
                    return {"text": txt, "finishReason": fin, "provider": f"NVIDIA NIM ({short_name})", "isLocal": False}
            else:
                errors.append(f"NVIDIA {model.split('/')[-1]}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"NVIDIA {model.split('/')[-1]}: {type(e).__name__}")
    return None


# 4. DeepSeek Direct API
async def _call_deepseek_direct(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    msgs = _contents_to_openai_messages(contents, sys_prompt, max_chars=28000)
    for model in ["deepseek-chat", "deepseek-reasoner"]:
        try:
            r = await client.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": 8192, "temperature": 0.3},
            )
            if r.status_code == 200:
                data = r.json()
                ch = (data.get("choices") or [{}])[0]
                txt = (ch.get("message") or {}).get("content") or ""
                if txt:
                    fin = "MAX_TOKENS" if ch.get("finish_reason") == "length" else "STOP"
                    return {"text": txt, "finishReason": fin, "provider": f"DeepSeek ({model})", "isLocal": False}
            else:
                errors.append(f"DeepSeek {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"DeepSeek {model}: {type(e).__name__}")
    return None


# 5. Anthropic Claude Direct API
async def _call_anthropic_direct(client: httpx.AsyncClient, api_key: str, contents: List[dict], sys_prompt: str, errors: list) -> Optional[dict]:
    anthropic_msgs = []
    for c in contents:
        role = "assistant" if c.get("role") == "model" else "user"
        parts = c.get("parts") or []
        txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
        if len(txt) > 28000:
            txt = txt[:28000] + "\n...[truncated]"
        if anthropic_msgs and anthropic_msgs[-1]["role"] == role:
            anthropic_msgs[-1]["content"] += "\n\n" + (txt or "Continue")
        else:
            anthropic_msgs.append({"role": role, "content": txt or "Hello"})
    if not anthropic_msgs or anthropic_msgs[0]["role"] != "user":
        anthropic_msgs.insert(0, {"role": "user", "content": "Hello"})

    models = ["claude-sonnet-4-20250514", "claude-3-7-sonnet-20250219", "claude-3-5-sonnet-latest"]
    for model in models:
        try:
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": model,
                    "system": sys_prompt,
                    "messages": anthropic_msgs,
                    "max_tokens": 8192,
                    "temperature": 0.3,
                },
            )
            if r.status_code == 200:
                data = r.json()
                blocks = data.get("content") or []
                txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
                if txt:
                    fin = "MAX_TOKENS" if data.get("stop_reason") == "max_tokens" else "STOP"
                    return {"text": txt, "finishReason": fin, "provider": f"Claude ({model})", "isLocal": False}
            else:
                errors.append(f"Claude {model}: HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Claude {model}: {type(e).__name__}")
    return None


# 6. Groq Fast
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
        valid = [m.get("id") for m in data if (m.get("id") or "") and not any(s in m.get("id", "").lower() for s in skip)]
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
                json={"model": model, "messages": msgs, "max_tokens": 4096, "temperature": 0.4},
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


# 7. OpenRouter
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
                json={"model": model, "messages": msgs, "max_tokens": 4096, "temperature": 0.4},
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
    active = []
    if os.getenv("GEMINI_API_KEY", "").strip():
        active.append("Gemini")
    if os.getenv("GROQ_API_KEY", "").strip():
        active.append("Groq")
    if os.getenv("MISTRAL_API_KEY", "").strip():
        active.append("Codestral")
    if os.getenv("NVIDIA_API_KEY", "").strip():
        active.append("NVIDIA NIM")
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        active.append("DeepSeek")
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        active.append("Claude")
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        active.append("OpenRouter")
    return {"status": "ok", "server_ai_ready": len(active) > 0, "active_providers": active}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    keys = {
        "gemini": (os.getenv("GEMINI_API_KEY") or req.gemini_key or "").strip(),
        "groq": (os.getenv("GROQ_API_KEY") or req.groq_key or "").strip(),
        "mistral": (os.getenv("MISTRAL_API_KEY") or req.mistral_key or "").strip(),
        "nvidia": (os.getenv("NVIDIA_API_KEY") or req.nvidia_key or "").strip(),
        "deepseek": (os.getenv("DEEPSEEK_API_KEY") or req.deepseek_key or "").strip(),
        "claude": (os.getenv("ANTHROPIC_API_KEY") or req.anthropic_key or "").strip(),
        "openrouter": (os.getenv("OPENROUTER_API_KEY") or req.openrouter_key or "").strip(),
    }
    errors: list[str] = []

    has_media = _has_inline_media(req.contents)
    is_coding = _is_coding_request(req.contents, req.mode or "")

    # Smart Coding Router order
    if has_media:
        order = ["gemini", "claude", "mistral", "nvidia", "deepseek", "groq", "openrouter"]
    elif is_coding:
        order = ["claude", "deepseek", "mistral", "nvidia", "gemini", "groq", "openrouter"]
    else:
        order = ["gemini", "groq", "mistral", "nvidia", "deepseek", "claude", "openrouter"]

    # If user explicitly picked an engine, prioritize it first
    sel = (req.engine or "auto").lower()
    if sel in order:
        order = [sel] + [x for x in order if x != sel]

    async with httpx.AsyncClient(timeout=75.0) as client:
        for provider in order:
            key = keys.get(provider, "")
            if not key:
                continue
            res = None
            if provider == "gemini":
                res = await _call_gemini(client, key, req.contents, req.system_prompt, errors)
            elif provider == "mistral":
                res = await _call_mistral(client, key, req.contents, req.system_prompt, errors)
            elif provider == "nvidia":
                res = await _call_nvidia(client, key, req.contents, req.system_prompt, errors)
            elif provider == "deepseek":
                res = await _call_deepseek_direct(client, key, req.contents, req.system_prompt, errors)
            elif provider == "claude":
                res = await _call_anthropic_direct(client, key, req.contents, req.system_prompt, errors)
            elif provider == "groq":
                res = await _call_groq(client, key, req.contents, req.system_prompt, errors)
            elif provider == "openrouter":
                res = await _call_openrouter(client, key, req.contents, req.system_prompt, sel, errors)

            if res:
                return res

    detail = " | ".join(errors) if errors else "No API keys configured on server or client."
    return {
        "text": f"⚠️ Cloud AI error: {detail}\n\n(Render Environment Variables ya Settings ⚙️ mein API key check karein.)",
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
