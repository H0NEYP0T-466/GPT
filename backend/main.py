from fastapi import FastAPI
import uvicorn
import logging
import os
from run import load_model, generate
from fastapi.middleware.cors import CORSMiddleware


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app=FastAPI(title="GPT API", description="GPT-1", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_model = None


def get_model():
    global _model
    if _model is None:
        weights_path = os.path.join(os.path.dirname(__file__), "model", "GPT.pt")
        _model = load_model(weights_path)
    return _model


@app.get("/generate")
def generate_text(tokens: int = 500, prompt: str = "", temperature: float = 0.8):
    model = get_model()
    return {"text": generate(model, prompt=prompt, max_new_tokens=tokens, temperature=temperature)}


if __name__ == "__main__":
    logger.info("Starting server...")
    uvicorn.run(
        "main:app",
        port=8010,
        reload=True,
    )

