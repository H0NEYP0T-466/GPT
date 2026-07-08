import logging
import torch
from config.tokenizer import make_tokenizer
from attention.multi_head.Multihead_attention import bigramModel

logger = logging.getLogger(__name__)
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(weights_path="model/GPT.pt"):
    """Load a model bundled with its own tokenizer.

    The checkpoint is self-contained: it carries the vocab_size and the
    character list (chars) used during training, so the model weights and
    the token <-> index mapping always line up. Swapping GPT.pt files swaps
    both at once.
    """
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)

    model_vocab_size = checkpoint["vocab_size"]
    chars = checkpoint.get("chars")

    m = bigramModel(vocab_size=model_vocab_size).to(device)
    m.load_state_dict(checkpoint["model_state"])
    m.eval()

    if chars is not None:
        encoder, decoder, _ = make_tokenizer(chars)
    else:
        logger.warning(
            "Checkpoint has no 'chars' (saved with an older train.py). "
            "Falling back to the current dataset tokenizer — this will "
            "mis-tokenize if the dataset since changed. Re-train/save to fix."
        )
        from config.tokenizer import encoder, decoder

    m._encoder = encoder
    m._decoder = decoder
    return m


def generate(m, prompt="", max_new_tokens=500, temperature=0.8):
    encoder = m._encoder
    decoder = m._decoder

    if prompt:
        idx = torch.tensor([encoder(prompt)], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -256:]
            logits, _ = m(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

    return decoder(idx[0].tolist())


if __name__ == "__main__":
    import os

    weights_path = os.path.join(os.path.dirname(__file__), "model", "GPT.pt")
    print(f"Loading model from {weights_path}...")
    model = load_model(weights_path)
    print("Model loaded. Generating text...\n")
    print(generate(model, max_new_tokens=1000))
