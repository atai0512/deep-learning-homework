import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from vocab import Vocab

class Seq2seqLSTMLuong(nn.Module):

    def __init__(self, d_model: int, n_encoder: int, n_decoder: int, dropout: float, vocab: Vocab):
        super().__init__()
        assert n_encoder == n_decoder, "Khởi tạo từ encoder cần số lớp bằng nhau"

        self.vocab = vocab
        self.d_model = d_model

        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx)

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0
        )

        self.decoder = nn.LSTM(
            input_size=2 * d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0
        )

        self.attn_w = nn.Linear(d_model, d_model, bias=False)
        self.attn_combine = nn.Linear(2 * d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(d_model, vocab.total_tgt_tokens)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        mask = x != self.vocab.pad_idx
        lengths = mask.sum(dim=1).cpu()
        emb = self.dropout(self.src_embedding(x))
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, state = self.encoder(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        return enc_out, state, mask

    def decode_step(self, y_t, state, prev_feat, enc_out, keys, mask):
        emb = self.dropout(self.tgt_embedding(y_t))
        out, state = self.decoder(torch.cat([emb, prev_feat], dim=-1), state)

        scores = torch.bmm(keys, out.transpose(1, 2)).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.bmm(weights.unsqueeze(1), enc_out)
        feat = torch.tanh(self.attn_combine(torch.cat([ctx, out], dim=-1)))
        feat = self.dropout(feat)
        logit = self.output_head(feat).squeeze(1)
        return logit, state, feat

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        enc_out, state, mask = self.encode(x)
        keys = self.attn_w(enc_out)
        prev_feat = torch.zeros(x.size(0), 1, self.d_model, device=x.device)

        logits = []
        for t in range(y.size(1) - 1):
            logit, state, prev_feat = self.decode_step(y[:, t:t + 1], state, prev_feat, enc_out, keys, mask)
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
        keys = self.attn_w(enc_out)
        prev_feat = torch.zeros(bs, 1, self.d_model, device=x.device)

        y = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            logit, state, prev_feat = self.decode_step(y, state, prev_feat, enc_out, keys, mask)
            nxt = logit.argmax(dim=-1).masked_fill(finished, self.vocab.pad_idx)
            outputs.append(nxt.unsqueeze(1))
            finished = finished | (nxt == self.vocab.eos_idx)
            y = nxt.unsqueeze(1)
            if finished.all():
                break

        return torch.cat(outputs, dim=1)
    