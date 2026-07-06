from fastapi import FastAPI
import uvicorn
import logging
import os
from run import load_model, generate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

_model = None


def get_model():
    global _model
    if _model is None:
        weights_path = os.path.join(os.path.dirname(__file__), "model", "GPT.pt")
        _model = load_model(weights_path)
    return _model


@app.get("/generate")
def generate_text():
    model = get_model()
    return generate(model, max_new_tokens=500)


if __name__ == "__main__":
    logger.info("Starting server...")
    uvicorn.run(
        "main:app",
        port=8010,
        reload=True,
    )

