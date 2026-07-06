import torch
import torch.nn as nn
from torch.nn import functional as F
from config.tokenizer import vocab_size,xb,yb,decoder
n_embed=384
n_head=6
n_layer=6
dropout_rate=0.2
block_size=256
device='cuda' if torch.cuda.is_available() else 'cpu'


torch.manual_seed(1337)

class multi_headAttention(nn.Module):
    def __init__(self,num_heads,head_size):
        super().__init__()
        self.heads=nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj=nn.Linear(num_heads*head_size,n_embed)
        self.dropout=nn.Dropout(dropout_rate)
    
    def forward(self,x):
        out=torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.proj(out)
        out=self.dropout(out)
        return out


class feedforward(nn.Module):
    def __init__(self,n_embed):
        super().__init__()
        self.net=nn.Sequential( 
            nn.Linear(n_embed,4*n_embed),
            nn.ReLU(),
            nn.Linear(4*n_embed,n_embed),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self,x):
        return self.net(x)

class block(nn.Module):
    def __init__(self,n_embed,head_size):
        super().__init__()
        self.sa_head=multi_headAttention(num_heads=4,head_size=head_size)
        self.ffwd=feedforward(n_embed)
        self.ln1=nn.LayerNorm(n_embed)
        self.ln2=nn.LayerNorm(n_embed)
    
    def forward(self,x):
        x=x+self.sa_head(self.ln1(x))
        x=x+self.ffwd(self.ln2(x))
        return x

class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.value=nn.Linear(n_embed,head_size,bias=False)
        self.key=nn.Linear(n_embed,head_size,bias=False)
        self.query=nn.Linear(n_embed,head_size,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))

        self.Dropout=nn.Dropout(dropout_rate)
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x)
        q=self.query(x)
        wei=q @ k.transpose(-2,-1) * (k.size(-1))**-0.5
        wei=wei.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        wei=F.softmax(wei,dim=-1)
        wei=self.Dropout(wei)
        v=self.value(x)
        out=wei @ v
        return out

class bigramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table=nn.Embedding(vocab_size,n_embed)
        self.position_embedding_table=nn.Embedding(block_size,n_embed)
        self.lm_head = nn.Linear(n_embed,  vocab_size)
        self.blocks=nn.Sequential(*[block(n_embed,head_size=n_embed//n_head) for _ in range(n_layer)])
        self.ln_f=nn.LayerNorm(n_embed)
        self.lm_head=nn.Linear(n_embed,vocab_size)
        
     
    def forward(self,idx,targets=None):
        B,T=idx.shape
        tok_embed=self.token_embedding_table(idx)
        pos_embed=self.position_embedding_table(torch.arange(T,device=device))
        x=tok_embed + pos_embed
        x=self.blocks(x)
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

idx=torch.zeros((1,1),dtype=torch.long,device=device)

print("---"*10)
def random():
    return(decoder(m.generate(idx,max_new_tokens=10000)[0].tolist()))


print(random())
