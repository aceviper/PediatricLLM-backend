from pedi_module import pedi_inference
from gemini_module import gemini_generate

def handle_medical_query(user_text):
    condition = pedi_inference(user_text)
    prompt = f"Explain to a parent what {condition} means, with gentle advice and a disclaimer."
    return gemini_generate(prompt)
