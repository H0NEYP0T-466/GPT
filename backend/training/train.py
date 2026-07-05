import torch
from config.tokenizer import getbatch, vocab_size,xb,yb
from attention.multi_head.Multihead_attention import bigramModel,random

m=bigramModel()

optimizer=torch.optim.AdamW(m.parameters(),lr=3e-4)
batch_size=64
eval_iters = 200
eval_interval = 500


def estimate_loss():
    out = {}
    m.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = getbatch(split)
            logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

for steps in range(5000):
      xb, yb = getbatch("train")
      logits, loss = m.forward(xb,yb)
      optimizer.zero_grad(set_to_none  =True)
      loss.backward()
      optimizer.step()

      if steps % eval_interval == 0:
          losses = estimate_loss()
          print(f"step {steps}: train  loss {losses['train']:.4f}, val loss {losses['val']:.4f}")


print("Generating text after training:",random())
    