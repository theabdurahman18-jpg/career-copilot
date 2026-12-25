"""Thin wrapper around the Groq API.

Two helpers used by the whole project:
  - ask(): plain text answer
  - ask_json(): answer parsed as a Python dict (for resume parsing, scoring, etc.)
"""
import json
import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key or key == "your_key_here":
            raise RuntimeError("GROQ_API_KEY missing. Copy .env.example to .env and add your key.")
        _client = Groq(api_key=key)
    return _client


def ask(prompt: str, system: str = "You are a helpful assistant.", temperature: float = 0.2) -> str:
    """Send a prompt and return the model's text reply."""
    resp = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def ask_json(prompt: str, system: str = "You are a helpful assistant.") -> dict:
    """Ask for JSON and return it parsed. Retries once if the reply is not valid JSON."""
    system = system + " Respond with valid JSON only. No markdown, no explanation."
    for _ in range(2):
        text = ask(prompt, system=system, temperature=0)
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            prompt += "\n\nYour last reply was not valid JSON. Return only the JSON object."
    raise ValueError("Model did not return valid JSON")
