from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import json
import re

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def getMacros(food:str) :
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
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise nutrition API."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        text = response.choices[0].message.content.strip()

        # clean markdown if present
        text = re.sub(r"```json|```", "", text).strip()

        data = json.loads(text)

        return FoodResponse(**data)

    except Exception as e:
        # fallback if anything fails
        fallback = fallback_data(food)
        return FoodResponse(**fallback)

