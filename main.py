
import os
import logging
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

# Konfiguracja
logging.basicConfig(level=logging.INFO)
load_dotenv()

app = FastAPI(title="POCONEAI API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenAI
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = AsyncOpenAI(api_key=API_KEY) if API_KEY else None


# Modele wiadomości
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = Field(default_factory=list)


# Strona główna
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


# Kontrola działania
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": "POCONEAI"
    }


# Czat AI
@app.post("/chat")
async def chat(data: ChatRequest):

    if not client:
        raise HTTPException(
            status_code=503,
            detail="Brakuje klucza OPENAI_API_KEY."
        )

    if not data.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Wiadomość nie może być pusta."
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś POCONEAI, pomocnym asystentem AI. "
                "Odpowiadasz po polsku, jasno i konkretnie."
            )
        }
    ]

    for item in data.history[-20:]:
        messages.append({
            "role": item.role,
            "content": item.content
        })

    messages.append({
        "role": "user",
        "content": data.message
    })

    try:
        result = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7
        )

        answer = result.choices[0].message.content

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="AI zwróciło pustą odpowiedź."
            )

        return {
            "reply": answer,
            "response": answer,
            "answer": answer
        }

    except HTTPException:
        raise

    except Exception:
        logging.exception("Blad OpenAI API")

        raise HTTPException(
            status_code=502,
            detail="Nie udało się uzyskać odpowiedzi AI."
        )
