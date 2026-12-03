import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from vocab import Vocab


class Seq2seqLSTM(nn.Module):

    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: float,
                 vocab: Vocab):
        super().__init__()
        assert n_encoder == n_decoder, "Khởi tạo decoder từ encoder cần số lớp bằng nhau"

        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx)

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(d_model, vocab.total_tgt_tokens)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        lengths = (x != self.vocab.pad_idx).sum(dim=1).cpu()
        emb = self.dropout(self.src_embedding(x))
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        _, (h, c) = self.encoder(packed)
        return h, c

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        state = self.encode(x)

        dec_in = y[:, :-1]
        target = y[:, 1:]

        emb = self.dropout(self.tgt_embedding(dec_in))
        out, _ = self.decoder(emb, state)
        logits = self.output_head(self.dropout(out))

        loss = self.loss(
            logits.reshape(-1, self.vocab.total_tgt_tokens),
            target.reshape(-1),
        )

        return loss

    @torch.no_grad()
    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        bs = x.size(0)
        state = self.encode(x)

        y = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            emb = self.tgt_embedding(y)
            out, state = self.decoder(emb, state)
            logit = self.output_head(out[:, -1])
            nxt = logit.argmax(dim=-1)
            nxt = nxt.masked_fill(finished, self.vocab.pad_idx)

            outputs.append(nxt.unsqueeze(1))
            finished = finished | (nxt == self.vocab.eos_idx)
            y = nxt.unsqueeze(1)

            if finished.all():
                break

        return torch.cat(outputs, dim=1)
