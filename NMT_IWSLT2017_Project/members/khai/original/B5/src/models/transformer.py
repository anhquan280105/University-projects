"""
Transformer encoder-decoder cho NMT (EN -> DE), tự cài đặt bằng PyTorch.

Tham khảo: Vaswani et al. (2017), "Attention Is All You Need".
Không dùng nn.Transformer / nn.MultiheadAttention; chỉ dùng các khối cơ
bản (Linear, Embedding, LayerNorm, Dropout).

Quy ước mask trong toàn bộ file (giống Bước 3):
    True  = được phép attend (token thật / vị trí quá khứ)
    False = bị chặn (padding / vị trí tương lai)

Kích thước:
    B = batch size, S = độ dài nguồn, T = độ dài đích,
    D = d_model, H = số head, d_k = D / H, V = kích thước vocab
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3


# ----------------------------------------------------------------------
# 1. Positional Encoding (sinusoidal)
# ----------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    r"""
    PE(pos, 2i)   = sin(pos / 10000^{2i/D})
    PE(pos, 2i+1) = cos(pos / 10000^{2i/D})
    Không có tham số học; lưu dưới dạng buffer.
    """

    def __init__(self, d_model, max_len=256):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)            # [L, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )                                                         # [D/2]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.max_len = max_len
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        """x: [B, L, D] -> x + PE[:L]."""
        length = x.size(1)
        if length > self.max_len:
            raise ValueError(
                f"Chuỗi dài {length} > max_len={self.max_len}. "
                "Tăng max_len trong config hoặc lọc câu dài."
            )
        return x + self.pe[:, :length].to(x.dtype)


# ----------------------------------------------------------------------
# 2. Multi-Head Attention
# ----------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    r"""
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V
    MultiHead = Concat(head_1..head_H) W^O
    M = 0 tại vị trí được phép, -inf (giá trị âm rất lớn) tại vị trí bị chặn.
    """

    def __init__(self, d_model, n_heads, attn_dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model phải chia hết cho n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def _split_heads(self, x):
        """[B, L, D] -> [B, H, L, d_k]."""
        b, length, _ = x.shape
        return x.view(b, length, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None, return_weights=False):
        """
        query: [B, Lq, D]; key/value: [B, Lk, D]
        mask:  Bool, broadcast được tới [B, H, Lq, Lk]; True = được attend.
        """
        b, lq, _ = query.shape

        q = self._split_heads(self.w_q(query))                    # [B,H,Lq,dk]
        k = self._split_heads(self.w_k(key))                      # [B,H,Lk,dk]
        v = self._split_heads(self.w_v(value))                    # [B,H,Lk,dk]

        scores = torch.matmul(q, k.transpose(-2, -1))             # [B,H,Lq,Lk]
        scores = scores / math.sqrt(self.d_k)

        if mask is not None:
            # Dùng finfo.min thay -inf để không sinh NaN khi chạy fp16/AMP
            scores = scores.masked_fill(
                ~mask, torch.finfo(scores.dtype).min
            )

        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(self.attn_dropout(weights), v)         # [B,H,Lq,dk]
        out = out.transpose(1, 2).contiguous().view(b, lq, self.d_model)
        out = self.w_o(out)

        if return_weights:
            return out, weights
        return out


# ----------------------------------------------------------------------
# 3. Position-wise Feed-Forward
# ----------------------------------------------------------------------
class FeedForward(nn.Module):
    """FFN(x) = W2 · dropout(ReLU(W1 x + b1)) + b2."""

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ----------------------------------------------------------------------
# 4. Encoder / Decoder layer
# ----------------------------------------------------------------------
class SublayerConnection(nn.Module):
    """
    Residual + LayerNorm, hỗ trợ hai biến thể:
      norm_first=False (Post-LN, bài báo gốc): x = LN(x + Drop(f(x)))
      norm_first=True  (Pre-LN):               x = x + Drop(f(LN(x)))
    Pre-LN ổn định hơn khi huấn luyện từ đầu với batch nhỏ.
    """

    def __init__(self, d_model, dropout, norm_first):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x, sublayer):
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """Self-attention -> FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout, attn_dropout,
                 norm_first):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout, norm_first)
        self.sub2 = SublayerConnection(d_model, dropout, norm_first)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda h: self.self_attn(h, h, h, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    """Masked self-attention -> cross-attention (lên encoder) -> FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout, attn_dropout,
                 norm_first):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout, norm_first)
        self.sub2 = SublayerConnection(d_model, dropout, norm_first)
        self.sub3 = SublayerConnection(d_model, dropout, norm_first)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.sub1(y, lambda h: self.self_attn(h, h, h, tgt_mask))
        y = self.sub2(
            y, lambda h: self.cross_attn(h, memory, memory, src_mask)
        )
        return self.sub3(y, self.ffn)


# ----------------------------------------------------------------------
# 5. Mask helpers
# ----------------------------------------------------------------------
def make_src_mask(src_ids, pad_id=PAD_ID):
    """[B, S] -> [B, 1, 1, S]; True = token thật."""
    return src_ids.ne(pad_id)[:, None, None, :]


def make_causal_mask(length, device=None):
    """[1, 1, T, T]; True ở tam giác dưới (gồm đường chéo)."""
    causal = torch.ones(length, length, dtype=torch.bool, device=device)
    return torch.tril(causal)[None, None, :, :]


def make_tgt_mask(tgt_ids, pad_id=PAD_ID):
    """Causal mask AND padding mask của đích -> [B, 1, T, T]."""
    pad_mask = tgt_ids.ne(pad_id)[:, None, None, :]               # [B,1,1,T]
    causal = make_causal_mask(tgt_ids.size(1), tgt_ids.device)    # [1,1,T,T]
    return pad_mask & causal


# ----------------------------------------------------------------------
# 6. Mô hình đầy đủ
# ----------------------------------------------------------------------
class TransformerNMT(nn.Module):
    """
    Transformer encoder-decoder với vocab EN/DE riêng.

    forward(src_ids, tgt_in) -> logits [B, T, V_tgt]
        src_ids: en_ids từ collate_batch  (w1..wn, EOS, PAD...)
        tgt_in : de_ids[:, :-1]           (BOS, w1..wm, ...)
        nhãn   : de_ids[:, 1:]            (w1..wm, EOS, ...)
    """

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512,
                 n_heads=4, num_encoder_layers=6, num_decoder_layers=6,
                 d_ff=1024, dropout=0.3, attn_dropout=0.1, max_len=256,
                 norm_first=True, tie_output_embedding=True,
                 pad_id=PAD_ID):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.max_len = max_len
        self.norm_first = norm_first

        self.src_embed = nn.Embedding(
            src_vocab_size, d_model, padding_idx=pad_id
        )
        self.tgt_embed = nn.Embedding(
            tgt_vocab_size, d_model, padding_idx=pad_id
        )
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.embed_dropout = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout, attn_dropout,
                         norm_first)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, attn_dropout,
                         norm_first)
            for _ in range(num_decoder_layers)
        ])

        # Pre-LN cần LayerNorm cuối cho đầu ra encoder/decoder
        self.encoder_norm = (
            nn.LayerNorm(d_model) if norm_first else nn.Identity()
        )
        self.decoder_norm = (
            nn.LayerNorm(d_model) if norm_first else nn.Identity()
        )

        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        self._reset_parameters()

        # Weight tying: lớp output dùng chung ma trận với embedding DE
        if tie_output_embedding:
            self.output_proj.weight = self.tgt_embed.weight

    def _reset_parameters(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name:
                nn.init.xavier_uniform_(p)
        for emb in (self.src_embed, self.tgt_embed):
            nn.init.normal_(emb.weight, mean=0.0, std=self.d_model ** -0.5)
            with torch.no_grad():
                emb.weight[self.pad_id].zero_()
        nn.init.zeros_(self.output_proj.bias)

    # ---- các bước con (tách ra để dùng khi suy luận) ----
    def _embed(self, embedding, ids):
        # Nhân sqrt(D) để embedding cùng thang đo với PE
        x = embedding(ids) * math.sqrt(self.d_model)
        return self.embed_dropout(self.pos_enc(x))

    def encode(self, src_ids, src_mask=None):
        """-> memory [B, S, D], src_mask [B, 1, 1, S]."""
        if src_mask is None:
            src_mask = make_src_mask(src_ids, self.pad_id)
        x = self._embed(self.src_embed, src_ids)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.encoder_norm(x), src_mask

    def decode(self, tgt_in, memory, src_mask, target_mask=None):
        """
        -> logits [B, T, V]; hoặc [N, V] nếu truyền target_mask [B, T]
        (chỉ chiếu ra vocab tại N vị trí True).
        """
        tgt_mask = make_tgt_mask(tgt_in, self.pad_id)
        y = self._embed(self.tgt_embed, tgt_in)
        for layer in self.decoder_layers:
            y = layer(y, memory, tgt_mask, src_mask)
        h = self.decoder_norm(y)
        if target_mask is not None:
            h = h[target_mask]                                    # [N, D]
        return self.output_proj(h)

    def forward(self, src_ids, tgt_in, target_mask=None):
        """
        target_mask (tùy chọn, dùng khi huấn luyện): Bool [B, T], True tại
        các vị trí có nhãn thật (tgt_out != PAD). Khi đó chỉ tính logits ở
        các vị trí này -> trả về [N, V] thay vì [B, T, V].
        Với batch 64 câu xáo ngẫu nhiên, ~69% vị trí đầu ra là PAD, nên
        cách này giảm mạnh bộ nhớ và thời gian của lớp chiếu ra 30K từ.
        """
        memory, src_mask = self.encode(src_ids)
        return self.decode(tgt_in, memory, src_mask, target_mask)

    # ---- suy luận ----
    @torch.no_grad()
    def greedy_decode(self, src_ids, max_len_a=1.2, max_len_b=10,
                      bos_id=BOS_ID, eos_id=EOS_ID):
        """
        Giải mã tham lam theo batch.
        Độ dài sinh tối đa = a * len(src) + b (giới hạn bởi max_len).
        Trả về tensor [B, T_out] (không gồm BOS; sau EOS là PAD).
        """
        was_training = self.training
        self.eval()

        memory, src_mask = self.encode(src_ids)
        b = src_ids.size(0)
        src_len = src_ids.ne(self.pad_id).sum(dim=1)
        limit = int(max_len_a * src_len.max().item() + max_len_b)
        limit = min(limit, self.max_len - 1)

        ys = torch.full((b, 1), bos_id, dtype=torch.long,
                        device=src_ids.device)
        finished = torch.zeros(b, dtype=torch.bool, device=src_ids.device)

        for _ in range(limit):
            logits = self.decode(ys, memory, src_mask)            # [B,t,V]
            next_token = logits[:, -1].argmax(dim=-1)              # [B]
            next_token = next_token.masked_fill(finished, self.pad_id)
            ys = torch.cat([ys, next_token[:, None]], dim=1)
            finished |= next_token.eq(eos_id)
            if finished.all():
                break

        if was_training:
            self.train()
        return ys[:, 1:]


# ----------------------------------------------------------------------
# 7. Tiện ích
# ----------------------------------------------------------------------
def count_parameters(model):
    """Đếm tham số học được (tham số dùng chung chỉ đếm một lần)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_transformer(model_cfg, src_vocab_size, tgt_vocab_size):
    """Tạo mô hình từ phần `model:` của file YAML."""
    keys = [
        "d_model", "n_heads", "num_encoder_layers", "num_decoder_layers",
        "d_ff", "dropout", "attn_dropout", "max_len", "norm_first",
        "tie_output_embedding",
    ]
    kwargs = {k: model_cfg[k] for k in keys if k in model_cfg}
    return TransformerNMT(src_vocab_size, tgt_vocab_size, **kwargs)
