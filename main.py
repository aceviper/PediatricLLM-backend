from fastapi import FastAPI
from schema import TextChatRequest, VoiceChatRequest, ChatResponse
from deepgram_module import deepgram_stt, deepgram_tts
from utils import handle_medical_query
from gemini_module import gemini_generate
import os

app = FastAPI(title="PediChat+ Voice & Text API")

@app.post("/chat/text", response_model=ChatResponse)
def chat_text(request: TextChatRequest):
    text = request.text
    response_text = handle_medical_query(text)
    audio_path = deepgram_tts(response_text)
    return ChatResponse(text=response_text, audio_path=audio_path)

@app.post("/chat/voice", response_model=ChatResponse)
def chat_voice(request: VoiceChatRequest):
    text = deepgram_stt(request.audio_url)
    response_text = handle_medical_query(text)
    audio_path = deepgram_tts(response_text)
    return ChatResponse(text=response_text, audio_path=audio_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
