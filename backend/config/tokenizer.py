from .preprocessing import clean
from pathlib import Path
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

path = Path(__file__).parent.parent / "dataset/input.txt"
with open(path, "r") as f:
    dataset = f.read()

chars = clean(dataset)
vocab_size = len(chars)


def make_tokenizer(chars_list):
    """Build (encoder, decoder, vocab_size) from a fixed character list.

    The model is trained over a specific vocabulary, so inference must use
    the exact same character<->index mapping the model was trained with.
    """
    char_to_idx = {ch: i for i, ch in enumerate(chars_list)}

    def encoder(text):
        return [char_to_idx[c] for c in text]

    def decoder(indices):
        return ''.join([chars_list[i] for i in indices])

    return encoder, decoder, len(chars_list)


encoder, decoder, _ = make_tokenizer(chars)


finalData = torch.tensor(encoder(dataset), dtype=torch.long)

n = int(0.8 * len(finalData))
train_data = finalData[:n]
test_data = finalData[n:]

torch.manual_seed(1337)
batch_size = 64
context_window = 256


def getbatch(split):
    data = train_data if split == "train" else test_data
    ix = torch.randint(len(data) - context_window, (batch_size,))
    x = torch.stack([data[i:i + context_window] for i in ix])
    y = torch.stack([data[i + 1:i + context_window + 1] for i in ix])
    return x.to(device), y.to(device)


