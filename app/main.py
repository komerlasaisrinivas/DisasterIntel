
from pathlib import Path
import json
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="DisasterIntel API",
    description="BERT-based disaster and humanitarian tweet classification API",
    version="1.0.0"
)

templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))

tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
model = AutoModelForSequenceClassification.from_pretrained(BASE_DIR)
model.eval()

with open(BASE_DIR / "label_mapping.json", encoding="utf-8") as f:
    label_mapping = json.load(f)

id2label = {int(k): v for k, v in label_mapping["id2label"].items()}

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.post("/predict")
def predict(request: PredictionRequest):
    inputs = tokenizer(
        request.text,
        truncation=True,
        max_length=128,
        padding=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]
        predicted_id = int(torch.argmax(probabilities).item())

    return {
        "text": request.text,
        "predicted_class": id2label[predicted_id],
        "confidence": round(float(probabilities[predicted_id].item()), 4),
        "probabilities": {
            id2label[i]: round(float(probabilities[i].item()), 4)
            for i in range(len(probabilities))
        }
    }
