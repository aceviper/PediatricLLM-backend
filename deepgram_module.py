import requests

DEEPGRAM_API_KEY = "your-deepgram-key"

def deepgram_stt(audio_url):
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    r = requests.post("https://api.deepgram.com/v1/listen", headers=headers, json={"url": audio_url})
    return r.json()["results"]["channels"][0]["alternatives"][0]["transcript"]

def deepgram_tts(text):
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    r = requests.post(
        "https://api.deepgram.com/v1/speak?model=aura-asteria-en",
        headers=headers,
        json={"text": text}
    )
    # Save to file for playback
    audio_filename = "response_audio.wav"
    with open(audio_filename, "wb") as f:
        f.write(r.content)
    return audio_filename
