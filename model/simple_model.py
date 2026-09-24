import numpy as np
import torch
import torch.nn as nn

VOCAB = ["hello", "hi", "good", "morning", "bye", "goodbye", "see", "you", "<pad>"]
VOCAB_SIZE = len(VOCAB)
WORD_TO_IDX = {word: idx for idx, word in enumerate(VOCAB)}
IDX_TO_WORD = {idx: word for idx, word in enumerate(VOCAB)}

class TinyTextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 8)
        self.linear = nn.Linear(8, VOCAB_SIZE)

    def forward(self, x):
        return self.linear(self.embedding(x))

def initial_parameters():
    model = TinyTextModel()
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]