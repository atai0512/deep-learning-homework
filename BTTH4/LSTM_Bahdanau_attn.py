import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
# from typing import Tuple

from vocab import Vocab

class Seq2seqLSTMBahdanau(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 n_encoder: int, 
                 n_decoder: int,
                 dropout: int, 
                 vocab: Vocab
    ):
        super().__init__()

        assert n_encoder == n_encoder, "Khởi tạo decoder từ encoder cần số lớp bằng nhau"

        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens, 
            embedding_dim=d_model, 
            padding_idx=vocab.pad_idx
        )
        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )
        
        self.encoder = nn.LSTM(
            input_size=d_model, 
            hidden_size=d_model, 
            num_layers=n_encoder, 
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0,
            bidirectional=True
        )

        # self.attn_weights = nn.Linear(
        #     in_features=4*d_model,
        #     out_features=1
        # )

        self.bridge_h = nn.Linear(2 * d_model, d_model)
        self.bridge_c = nn.Linear(2 * d_model, d_model)

        self.attn_query = nn.Linear(d_model, d_model)
        self.attn_key = nn.Linear(2 * d_model, d_model, bias=False)
        self.attn_v = nn.Linear(d_model, 1, bias=False)

        self.decoder = nn.LSTM(
            input_size=3*d_model,
            hidden_size=d_model,
            num_layers=n_decoder, 
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        
        self.output_head = nn.Linear(
            in_features=3*d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        bs, src_len = x.shape
        mask = x != self.vocab.pad_idx
        lengths = mask.sum(dim=1).cpu()

        emb = self.dropout(self.src_embedding(x))
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.encoder(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src_len)

        def merge(s: torch.Tensor, bridge: nn.Linear) -> torch.Tensor:
            s = s.view(self.n_encoder, 2, bs, self.d_model)
            s = torch.cat([s[:, 0], s[:, 1]], dim=-1)
            return torch.tanh(bridge(s)).contiguous()

        state = (merge(h, self.bridge_h), merge(c, self.bridge_c))
        return enc_out, state, mask

    def attend(self, query: torch.Tensor, enc_out: torch.Tensor, keys: torch.tensor, mask: torch.Tensor) -> torch.Tensor:
        energy = torch.tanh(keys + self.attn_query(query).unsqueeze(1))
        scores = self.attn_v(energy).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), enc_out)

    def decode_step(self, y_t: torch.Tensor, state, enc_out, keys, mask):
        h, c = state
        emb = self.dropout(self.tgt_embedding(y_t))
        ctx = self.attend(h[-1], enc_out, keys, mask)
        out, (h, c) = self.decoder(torch.cat([emb, ctx], dim=-1), (h, c))
        feat = self.dropout(torch.cat([out, ctx], dim=-1))
        logit = self.output_head(feat).squeeze(1)
        return logit, (h, c)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        enc_out, state, mask = self.encode(x)
        keys = self.attn_key(enc_out)

        logits = []
        for t in range(y.size(1) - 1):
            logit, state = self.decode_step(y[:, t:t + 1], state, enc_out, keys, mask)
            logits.append(logit)
        logits = torch.stack(logits, dim=1)

        return self.loss(
            logits.reshape(-1, self.vocab.total_tgt_tokens),
            y[:, 1:].reshape(-1),
        )
    @torch.no_grad()
    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        bs = x.size(0)
        enc_out, state, mask = self.encode(x)
        keys = self.attn_key(enc_out)

        y = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            logit, state = self.decode_step(y, state, enc_out, keys, mask)
            nxt = logit.argmax(dim=-1).masked_fill(finished, self.vocab.pad_idx)

            outputs.append(nxt.unsqueeze(1))
            finished = finished | (nxt == self.vocab.eos_idx)
            y = nxt.unsqueeze(1)

            if finished.all():
                break

        return torch.cat(outputs, dim=1)
