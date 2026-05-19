"""
Transformer 编码器-解码器机器翻译模型
功能：实现带位置编码的 Seq2Seq Transformer（中→英）
"""
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """正弦位置编码"""

    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerNMT(nn.Module):
    """
    神经机器翻译：中文编码 → 英文解码。
    使用独立源/目标位置编码，输出层与目标嵌入权重绑定以加速收敛。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_len: int,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.max_len = max_len

        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.src_pos = PositionalEncoding(d_model, max_len, dropout)
        self.tgt_pos = PositionalEncoding(d_model, max_len, dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size, bias=False)
        # 权重绑定：提升低资源 NMT 收敛稳定性
        self.fc_out.weight = self.tgt_embed.weight

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def make_pad_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
        return seq == pad_idx

    @staticmethod
    def make_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        """float mask：被遮蔽位置为 -inf（PyTorch Transformer 推荐格式）"""
        mask = torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)
        return mask

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_pad = self.make_pad_mask(src, self.pad_idx)
        tgt_pad = self.make_pad_mask(tgt_in, self.pad_idx)
        tgt_mask = self.make_causal_mask(tgt_in.size(1), src.device)

        src_emb = self.src_pos(self.src_embed(src) * math.sqrt(self.d_model))
        tgt_emb = self.tgt_pos(self.tgt_embed(tgt_in) * math.sqrt(self.d_model))

        out = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.fc_out(out)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int,
        repetition_penalty: float = 1.2,
    ) -> list[list[int]]:
        """贪心解码，对已出现 token 施加重复惩罚，避免坍缩为单一词"""
        self.eval()
        src_pad = self.make_pad_mask(src, self.pad_idx)
        src_emb = self.src_pos(self.src_embed(src) * math.sqrt(self.d_model))
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_pad)

        batch_size = src.size(0)
        ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
        outputs = [[] for _ in range(batch_size)]

        for _ in range(max_len):
            tgt_mask = self.make_causal_mask(ys.size(1), src.device)
            tgt_emb = self.tgt_pos(self.tgt_embed(ys) * math.sqrt(self.d_model))
            dec_out = self.transformer.decoder(
                tgt_emb,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad,
            )
            logits = self.fc_out(dec_out[:, -1])
            # 重复惩罚：降低已生成 token 的 logit
            if repetition_penalty > 1.0:
                for b in range(batch_size):
                    for tok in set(outputs[b]):
                        logits[b, tok] /= repetition_penalty

            next_tok = logits.argmax(dim=-1)
            for b in range(batch_size):
                if not finished[b]:
                    tid = next_tok[b].item()
                    outputs[b].append(tid)
                    if tid == eos_id:
                        finished[b] = True
            if finished.all():
                break
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        return outputs
