import requests

GEMINI_API_KEY = "your-gemini-key"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"

def gemini_generate(prompt: str):
    headers = {"Content-Type": "application/json"}
    params = {"key": GEMINI_API_KEY}
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    r = requests.post(GEMINI_URL, headers=headers, params=params, json=data)
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return "Sorry, I couldn’t process that."
