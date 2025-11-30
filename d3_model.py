import torch
import torch.nn as nn
import math
from transformers import PretrainedConfig, PreTrainedModel

class Config:
    batch_size = 8
    num_epochs = 10
    learning_rate = 5e-5
    hidden_size = 512
    num_attention_heads = 8
    num_hidden_layers = 6
    intermediate_size = 2048
    max_length = 128

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        norm = x.norm(dim=-1, keepdim=True) * (1.0 / math.sqrt(x.size(-1)))
        return self.weight * x / (norm + self.eps)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
    def forward(self, x, attention_mask=None):
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        attn_output, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        return attn_output

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm1 = RMSNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.SiLU(),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = RMSNorm(embed_dim)
    def forward(self, x, attention_mask=None):
        x = x + self.attn(self.norm1(x), attention_mask=attention_mask)
        x = x + self.ff(self.norm2(x))
        return x

class D3Model(nn.Module):
    def __init__(self, vocab_size, num_labels):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, Config.hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, Config.max_length, Config.hidden_size))
        self.layers = nn.ModuleList([
            TransformerBlock(Config.hidden_size, Config.num_attention_heads, Config.intermediate_size)
            for _ in range(Config.num_hidden_layers)
        ])
        self.norm = RMSNorm(Config.hidden_size)
        self.classifier = nn.Linear(Config.hidden_size, num_labels)
    def forward(self, input_ids, attention_mask=None, labels=None):
        bsz, seq_len = input_ids.size()
        x = self.embed_tokens(input_ids) + self.pos_embed[:, :seq_len, :]
        for layer in self.layers:
            x = layer(x, attention_mask)
        x = self.norm(x)
        pooled_output = x[:, 0, :]
        logits = self.classifier(pooled_output)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits}

class D3Config(PretrainedConfig):
    model_type = "d3"

    def __init__(self, vocab_size=50257, num_labels=8, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.num_labels = num_labels

class D3ForHF(PreTrainedModel):
    config_class = D3Config
    def __init__(self, config):
        super().__init__(config)
        self.model = D3Model(config.vocab_size, config.num_labels)
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        return self.model(input_ids, attention_mask, labels)
    def get_input_embeddings(self):
        return self.model.embed_tokens
    def set_input_embeddings(self, value):
        self.model.embed_tokens = value