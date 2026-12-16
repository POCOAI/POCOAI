
import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO)
load_dotenv()

app = FastAPI(title="POCONEAI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL")

client = AsyncOpenAI(api_key=API_KEY) if API_KEY else None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = Field(default_factory=list)


@app.get("/")
async def home():
    html_file = Path(__file__).parent / "index.html"

    if html_file.exists():
        return FileResponse(html_file)

    return {
        "status": "online",
        "app": "POCONEAI",
        "message": "POCONEAI działa!"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": "POCONEAI"
    }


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

    if not MODEL:
        raise HTTPException(
            status_code=503,
            detail="Brakuje ustawienia OPENAI_MODEL."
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
        logging.exception("Blad OpenAI API")
        raise HTTPException(
            status_code=502,
            detail="Nie udalo sie uzyskac odpowiedzi AI."
        )
