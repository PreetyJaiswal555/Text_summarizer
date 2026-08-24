from fastapi import FastAPI
from pydantic import BaseModel

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import re

from fastapi.responses import FileResponse

# initialize our fastapi
app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using T5",
    version="1.0"
)

# device setup (MUST come before model)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# load model
model = AutoModelForSeq2SeqLM.from_pretrained("my_model")
tokenizer = AutoTokenizer.from_pretrained("my_model")

model.to(device)
model.eval()

# input schema
class DialogueInput(BaseModel):
    dialogue: str


# cleaning function
def clean_data(text):
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()
    return text


# summarization function
def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue)

    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    # move tensors to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=120,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary


# API endpoint
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}


# homepage
@app.get("/")
async def home():
    return FileResponse("index.html")