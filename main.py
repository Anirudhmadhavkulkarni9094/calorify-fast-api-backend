from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import os
import json
import re
import logging

# Load env from .env into environment
load_dotenv()

# Configuration via environment variables (no pydantic BaseSettings)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
REVEAL_SECRETS = os.getenv("REVEAL_SECRETS", "false").lower() in ("1", "true", "yes")

logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO))
logger = logging.getLogger("calorify")

if REVEAL_SECRETS:
    logger.warning("OPENAI_API_KEY=%s", OPENAI_API_KEY)

app = FastAPI(title="Calorify API")

# Initialize client (attached to app.state for lifecycle management)
@app.on_event("startup")
def startup_event() -> None:
    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set. LLM calls will fail until set.")
        app.state.client = None
        return

    try:
        app.state.client = OpenAI(api_key=OPENAI_API_KEY)
        logger.info("OpenAI client initialized")
    except Exception as e:
        logger.exception("Failed to initialize OpenAI client: %s", e)
        app.state.client = None


@app.on_event("shutdown")
def shutdown_event() -> None:
    client = getattr(app.state, "client", None)
    if client:
        # OpenAI client doesn't require explicit close currently
        logger.info("shutting down OpenAI client")


# Request/response models
class FoodRequest(BaseModel):
    food: str


class FoodResponse(BaseModel):
    food: str
    calories: float
    protein: float
    carbs: float
    fat: float


# Simple fallback data
def fallback_data(food: str) -> Dict[str, Any]:
    defaults = {
        "banana": {"calories": 105, "protein": 1.3, "carbs": 27, "fat": 0.3},
        "egg": {"calories": 78, "protein": 6, "carbs": 0.6, "fat": 5},
    }
    return {"food": food, **defaults.get(food.lower(), {"calories": 100, "protein": 2, "carbs": 20, "fat": 1})}


# Helpers to clean and parse model output
def _clean_model_text(text: str) -> str:
    if not text:
        return text
    # remove markdown fences like ```json or ```
    text = re.sub(r"```\s*json", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```", "", text)
    text = text.strip()
    # find first { and last } to extract JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _extract_text_from_response(response: Any) -> str:
    # Try a few common shapes returned by OpenAI SDKs
    try:
        # direct .text attribute (some wrappers)
        if hasattr(response, "text") and isinstance(response.text, str):
            return response.text
    except Exception:
        pass

    try:
        # new Responses API: response.output -> list of items with content lists
        output = getattr(response, "output", None)
        if not output and isinstance(response, dict):
            output = response.get("output") or response.get("choices")

        parts = []
        if isinstance(output, list):
            for item in output:
                # item may be dict or object
                content = None
                if isinstance(item, dict):
                    content = item.get("content")
                else:
                    content = getattr(item, "content", None)

                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict):
                            t = c.get("text") or c.get("content")
                        else:
                            t = getattr(c, "text", None) or getattr(c, "content", None)
                        if isinstance(t, str):
                            parts.append(t)
                elif isinstance(content, str):
                    parts.append(content)

        # older Completions/Chat style
        if not parts:
            choices = getattr(response, "choices", None) or (response.get("choices") if isinstance(response, dict) else None)
            if choices and isinstance(choices, list):
                for ch in choices:
                    if isinstance(ch, dict):
                        # chat: ch['message']['content'] or completion: ch['text']
                        msg = ch.get("message")
                        if isinstance(msg, dict):
                            cont = msg.get("content")
                            if isinstance(cont, str):
                                parts.append(cont)
                            elif isinstance(cont, list):
                                for c in cont:
                                    if isinstance(c, dict) and isinstance(c.get("text"), str):
                                        parts.append(c.get("text"))
                        if isinstance(ch.get("text"), str):
                            parts.append(ch.get("text"))
                    else:
                        parts.append(str(ch))

        if parts:
            return "\n".join(parts)
    except Exception:
        pass

    # last resort: stringified response
    try:
        return str(response)
    except Exception:
        return ""


@app.post("/calories", response_model=FoodResponse)
def get_calories(request: FoodRequest) -> FoodResponse:
    food = request.food

    prompt = f"""
You are a nutrition API.
Return STRICT JSON only. No explanation.
Food: {food}
Format:
{{
  "food": "{food}",
  "calories": number,
  "protein": number,
  "carbs": number,
  "fat": number
}}
"""

    client = getattr(app.state, "client", None)
    if client is None:
        logger.warning("No OpenAI client available, returning fallback for '%s'", food)
        return FoodResponse(**fallback_data(food))

    try:
        # Use Responses API; call shape may vary by openai library version
        response = client.responses.create(model=OPENAI_MODEL, input=prompt)

        raw_text = _extract_text_from_response(response)
        cleaned = _clean_model_text(raw_text)

        data = json.loads(cleaned)

        # Validate required fields
        required = {"food", "calories", "protein", "carbs", "fat"}
        if not required.issubset(set(data.keys())):
            raise ValueError("model returned missing fields")

        return FoodResponse(**data)

    except Exception as e:
        logger.warning("LLM request/parse failed for '%s': %s", food, e)
        return FoodResponse(**fallback_data(food))


@app.get("/")
def health() -> Dict[str, str]:
    return {"status": "API running"}