from pydantic import BaseModel

class TextChatRequest(BaseModel):
    text: str

class VoiceChatRequest(BaseModel):
    audio_url: str

class ChatResponse(BaseModel):
    text: str
    audio_path: str
