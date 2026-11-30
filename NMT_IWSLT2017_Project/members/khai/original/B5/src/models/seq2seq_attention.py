"""Seq2Seq LSTM + Bahdanau Attention for EN->DE NMT.

Input convention inherited from Step 3:
  source EN: [w1, ..., wn, EOS]
  target DE: [BOS, w1, ..., wm, EOS]
  PAD=0, UNK=1, BOS=2, EOS=3

Architecture used for Khai's official run:
  - Separate source/target embeddings.
  - 2-layer unidirectional LSTM encoder and decoder.
  - Bahdanau additive attention, with bias-free W_enc and W_dec.
  - Decoder input = [target embedding; attention context].
  - Output projection = [decoder output; attention context] -> target vocab.
"""

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_ID = 0


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.encoder_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.decoder_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.energy_vector = nn.Parameter(torch.empty(hidden_dim))
        nn.init.uniform_(self.energy_vector, -1.0 / math.sqrt(hidden_dim),
                         1.0 / math.sqrt(hidden_dim))

    def forward(self, decoder_query, encoder_outputs, source_mask):
        """Returns context [B,H] and weights [B,S]. True in mask = real token."""
        projected_encoder = self.encoder_projection(encoder_outputs)
        projected_decoder = self.decoder_projection(decoder_query).unsqueeze(1)
        energy = torch.tanh(projected_encoder + projected_decoder)
        scores = torch.sum(energy * self.energy_vector, dim=-1).float()
        scores = scores.masked_fill(~source_mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.to(encoder_outputs.dtype).unsqueeze(1),
                            encoder_outputs).squeeze(1)
        return context, weights


class Seq2SeqBahdanau(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size,
                 embedding_dim=256, hidden_dim=512, num_layers=2,
                 dropout=0.3, pad_id=PAD_ID):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_id = pad_id

        self.src_embedding = nn.Embedding(src_vocab_size, embedding_dim,
                                          padding_idx=pad_id)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim,
                                          padding_idx=pad_id)
        self.embedding_dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.attention = BahdanauAttention(hidden_dim)
        self.decoder = nn.LSTM(
            input_size=embedding_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.output_projection = nn.Linear(hidden_dim * 2, tgt_vocab_size)

    def encode(self, source_ids):
        source_mask = source_ids.ne(self.pad_id)
        lengths = source_mask.sum(dim=1)
        if torch.any(lengths <= 0):
            raise ValueError("Phát hiện câu nguồn rỗng sau padding.")
        embedded = self.embedding_dropout(self.src_embedding(source_ids))
        packed = pack_padded_sequence(
            embedded, lengths.detach().cpu(), batch_first=True,
            enforce_sorted=False
        )
        packed_outputs, (hidden, cell) = self.encoder(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True,
            total_length=source_ids.size(1)
        )
        return encoder_outputs, (hidden, cell), source_mask

    def decode_step(self, input_token, decoder_state,
                    encoder_outputs, source_mask):
        hidden, cell = decoder_state
        context, attention_weights = self.attention(
            hidden[-1], encoder_outputs, source_mask
        )
        embedded = self.embedding_dropout(
            self.tgt_embedding(input_token)
        ).unsqueeze(1)
        decoder_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        decoder_output, (hidden, cell) = self.decoder(
            decoder_input, (hidden, cell)
        )
        features = torch.cat([decoder_output.squeeze(1), context], dim=-1)
        return features, (hidden, cell), attention_weights

    def sequence_loss(self, source_ids, target_ids,
                      teacher_forcing_ratio=1.0):
        """Token-summed CE for targets after BOS; PAD target positions excluded.

        Computes vocabulary logits only for non-PAD target positions to limit
        peak memory for the 30k target vocabulary.
        """
        if target_ids.size(1) < 2:
            raise ValueError("Câu đích phải có tối thiểu BOS và EOS/token.")

        encoder_outputs, decoder_state, source_mask = self.encode(source_ids)
        input_token = target_ids[:, 0]
        batch_size = target_ids.size(0)
        total_loss = source_ids.new_zeros((), dtype=torch.float32)
        total_tokens = int(target_ids[:, 1:].ne(self.pad_id).sum().item())

        for step in range(1, target_ids.size(1)):
            gold_token = target_ids[:, step]
            active = gold_token.ne(self.pad_id)

            features, decoder_state, _ = self.decode_step(
                input_token, decoder_state, encoder_outputs, source_mask
            )

            predicted_token = torch.full(
                (batch_size,), self.pad_id, dtype=torch.long,
                device=source_ids.device
            )

            # Ở mỗi bước còn target PAD, ít nhất một câu dài nhất vẫn có
            # token thật (bao gồm EOS), vì vậy active không rỗng.
            logits = self.output_projection(features[active])
            active_targets = gold_token[active]
            step_loss = F.cross_entropy(
                logits.float(), active_targets, reduction="sum",
                label_smoothing=0.0
            )
            total_loss = total_loss + step_loss
            predicted_token[active] = logits.detach().argmax(dim=-1)

            if step < target_ids.size(1) - 1:
                if teacher_forcing_ratio >= 1.0:
                    input_token = gold_token
                elif teacher_forcing_ratio <= 0.0:
                    input_token = predicted_token
                elif random.random() < teacher_forcing_ratio:
                    input_token = gold_token
                else:
                    input_token = predicted_token

        if total_tokens == 0:
            raise ValueError("Batch không có target token hợp lệ để tính loss.")
        return total_loss, total_tokens


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
