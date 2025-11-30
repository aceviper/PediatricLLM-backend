from transformers import AutoTokenizer
import torch
from d3_model import D3ForHF, D3Config

MODEL_PATH = "./pediD3_model"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load model
config = D3Config(vocab_size=tokenizer.vocab_size, num_labels=8)
model = D3ForHF.from_pretrained(MODEL_PATH, config=config)
model.eval()

# Example inference
def pedi_inference(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding="max_length")
    with torch.no_grad():
        outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        logits = outputs["logits"]
        label_id = logits.argmax(dim=1).item()
    LABELS = [
        'Asthma',
        'Migraine',
        'Acute nasopharyngitis (common cold)',
        'Fever of unknown origin',
        'Atopic dermatitis',
        'Otitis media',
        'Gastroenteritis',
        'Nausea and vomiting'
    ]
    return LABELS[label_id]

print(pedi_inference("Patient has a high fever and sore throat."))
