import torch
from config.tokenizer import getbatch, vocab_size, chars
from attention.multi_head.Multihead_attention import bigramModel
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
m = bigramModel(vocab_size=vocab_size).to(device)

optimizer = torch.optim.AdamW(m.parameters(), lr=3e-4)
batch_size = 64
eval_iters = 200
eval_interval = 500


def estimate_loss():
    out = {}
    m.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = getbatch(split)
            logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out


for steps in range(2500):
    xb, yb = getbatch("train")
    logits, loss = m.forward(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if steps % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {steps}: train  loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )


print("saving model after training")

save_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"
)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, f"GPT.pt")

torch.save(
    {
        "model_state": m.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "vocab_size": vocab_size,
        "chars": chars,
        "batch_size": batch_size,
    },
    save_path,
)

print(f"Model saved to: {save_path}")
