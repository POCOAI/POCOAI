from fastapi.responses import FileResponse
from pathlib import Path
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal
from openai import AsyncOpenAI

load_dotenv()

app = FastAPI(title="POCONEAI API")

@app.get("/")
async def home():
    html_file = Path(__file__).parent / "index.html"

    if not html_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Nie znaleziono index.html"
        )

    return FileResponse(html_file)

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-sol")

client = AsyncOpenAI(api_key=API_KEY) if API_KEY else None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []


@app.get("/")
async def home():
    return {
        "status": "online",
        "app": "POCONEAI",
        "message": "POCONEAI działa!
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(data: ChatRequest):

    if not data.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Wiadomość nie może być pusta."
        )

    if len(data.message) > 10000:
        raise HTTPException(
            status_code=400,
            detail="Wiadomość jest za długa."
        )

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Brakuje klucza OPENAI_API_KEY."
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś POCONEAI, pomocnym asystentem AI. "
                "Odpowiadasz po polsku, jasno i przyjaźnie."
            )
        }
    ]

    for item in data.history[-20:]:
        messages.append({
            "role": item.role,
            "content": item.content[:10000]
        })

    messages.append({
        "role": "user",
        "content": data.message
    })

    try:
        response = await client.responses.create(
            model=MODEL,
            input=messages
        )

        return {
            "status": "success",
            "reply": response.output_text
        }

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Nie udało się uzyskać odpowiedzi AI."
        )

