import torch
import torch.nn as nn
from torch.nn import functional as F
from config.tokenizer import vocab_size,xb,yb,decoder
n_embed=32
block_size=8
device='cuda' if torch.cuda.is_available() else 'cpu'


torch.manual_seed(1337)


class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.key=nn.Linear(n_embed,head_size,bias=False)
        self.query=nn.Linear(n_embed,head_size,bias=False)
        self.value=nn.Linear(n_embed,head_size,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x)
        q=self.query(x)
        wei=q @ k.transpose(-2,-1) * (k.size(-1))**-0.5
        wei=wei.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        wei=F.softmax(wei,dim=-1)
        v=self.value(x)
        out=wei @ v
        return out

class bigramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table=nn.Embedding(vocab_size,n_embed)
        self.position_embedding_table=nn.Embedding(block_size,n_embed)
        self.sa_head=Head(n_embed)
        self.lm_head=nn.Linear(n_embed,vocab_size)
    
    def forward(self,idx,targets=None):
        B,T=idx.shape
        tok_embed=self.token_embedding_table(idx)
        pos_embed=self.position_embedding_table(torch.arange(T,device=device))
        x=tok_embed + pos_embed
        x=self.sa_head(x)
        logits=self.lm_head(x)
        if targets is None:
            loss=None
        else:
            loss=F.cross_entropy(logits.view(-1,vocab_size),targets.view(-1))
        return logits,loss
    
    def generate(self,idx,max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond=idx[:,-block_size:]
            logits,loss=self(idx_cond)
            logits=logits[:,-1,:]
            probs=F.softmax(logits,dim=-1)
            idx_next=torch.multinomial(probs,num_samples=1)
            idx=torch.cat((idx,idx_next),dim=1)
        return idx



model=bigramModel()
m = model.to(device)

idx=torch.zeros((1,1),dtype=torch.long)

print("---"*10)
def random():
    return(decoder(m.generate(idx,max_new_tokens=1000)[0].tolist()))


print(random())
