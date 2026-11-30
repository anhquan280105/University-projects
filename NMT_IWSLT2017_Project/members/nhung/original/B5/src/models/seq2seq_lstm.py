import random
import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    Encoder LSTM cho Seq2Seq không Attention.
    Nhận chuỗi token nguồn, nhúng từ và đưa qua multi-layer LSTM.
    Hỗ trợ pack_padded_sequence khi có src_lengths để bỏ qua padding.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=2,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths=None):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))

        if src_lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded,
                src_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
            packed_outputs, (hidden, cell) = self.lstm(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                packed_outputs,
                batch_first=True
            )
        else:
            outputs, (hidden, cell) = self.lstm(embedded)

        # outputs: [batch_size, src_len, hidden_dim]
        # hidden/cell: [num_layers, batch_size, hidden_dim]
        return outputs, hidden, cell


class Decoder(nn.Module):
    """
    Decoder LSTM cho Seq2Seq không Attention.
    Nhận từng token tại mỗi bước giải mã, cập nhật trạng thái ẩn và dự đoán token tiếp theo.
    """

    def __init__(
        self,
        output_dim,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=2,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.output_dim = output_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, cell):
        # input_token: [batch_size] hoặc [batch_size, 1]
        if input_token.dim() == 1:
            input_token = input_token.unsqueeze(1)

        # embedded: [batch_size, 1, embedding_dim]
        embedded = self.dropout(self.embedding(input_token))

        # output: [batch_size, 1, hidden_dim]
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))

        # prediction: [batch_size, output_dim]
        prediction = self.fc_out(output.squeeze(1))

        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """
    Mô hình Seq2Seq LSTM hoàn chỉnh không có Attention (Baseline).
    Encoder nén chuỗi nguồn thành vector trạng thái (hidden, cell).
    Decoder giải mã tuần tự có hỗ trợ Teacher Forcing.
    """

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src,
        tgt,
        teacher_forcing_ratio=0.5,
        src_lengths=None
    ):
        # src: [batch_size, src_len]
        # tgt: [batch_size, tgt_len] (bắt đầu bằng <bos>)
        batch_size = tgt.shape[0]
        tgt_len = tgt.shape[1]

        if tgt_len <= 1:
            return torch.zeros(
                batch_size, 0, self.decoder.output_dim,
                device=src.device, dtype=torch.float32
            )

        _, hidden, cell = self.encoder(src, src_lengths=src_lengths)

        # Token đầu tiên đưa vào decoder là <bos> (tgt[:, 0])
        input_token = tgt[:, 0]

        predictions = []
        for t in range(1, tgt_len):
            prediction, hidden, cell = self.decoder(
                input_token,
                hidden,
                cell
            )
            predictions.append(prediction)

            use_teacher_forcing = (
                random.random() < teacher_forcing_ratio
            )

            if use_teacher_forcing:
                input_token = tgt[:, t]
            else:
                input_token = prediction.argmax(dim=1)

        # outputs: [batch_size, tgt_len - 1, output_dim]
        return torch.stack(predictions, dim=1)

    def translate(
        self,
        src,
        max_len=60,
        bos_idx=2,
        eos_idx=3,
        src_lengths=None
    ):
        """Greedy decoding sinh câu dịch từ câu nguồn."""
        self.eval()
        with torch.no_grad():
            _, hidden, cell = self.encoder(src, src_lengths=src_lengths)
            batch_size = src.size(0)
            input_token = torch.full(
                (batch_size,), bos_idx,
                dtype=torch.long, device=src.device
            )

            translated_tokens = []
            for _ in range(max_len):
                prediction, hidden, cell = self.decoder(
                    input_token,
                    hidden,
                    cell
                )
                next_token = prediction.argmax(dim=1)
                translated_tokens.append(next_token)
                input_token = next_token

            # [batch_size, max_len]
            return torch.stack(translated_tokens, dim=1)


def count_parameters(model):
    """Đếm tổng số tham số có thể huấn luyện (trainable parameters)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
