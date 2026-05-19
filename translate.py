"""
翻译推理工具
功能：加载模型，将中文句子批量翻译为英文 token 序列
"""
import argparse
from pathlib import Path

import torch

from config import Config
from data_utils import Vocab, load_chinese_lines
from model import TransformerNMT
from utils import get_device


@torch.no_grad()
def translate_sentences(
    model,
    zh_sentences: list[str],
    src_vocab,
    tgt_vocab,
    cfg: Config,
    device: torch.device,
    batch_size: int = 32,
) -> list[list[str]]:
    """
    将中文句子列表翻译为英文词列表（用于 BLEU 或写文件）。
    """
    model.eval()
    bos_id = tgt_vocab.token2id[cfg.bos_token]
    eos_id = tgt_vocab.token2id[cfg.eos_token]
    results = []

    for start in range(0, len(zh_sentences), batch_size):
        batch_zh = zh_sentences[start : start + batch_size]
        src_ids = [src_vocab.encode(zh, cfg.max_len) for zh in batch_zh]
        max_src = max(len(s) for s in src_ids)
        src = torch.full((len(src_ids), max_src), 0, dtype=torch.long)
        for i, s in enumerate(src_ids):
            src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src = src.to(device)

        raw_ids = model.greedy_decode(
            src, bos_id, eos_id, cfg.max_decode_len,
            repetition_penalty=getattr(cfg, "repetition_penalty", 1.2),
        )
        for ids in raw_ids:
            results.append(tgt_vocab.decode(ids))
    return results


def main():
    """命令行：对单句或测试集文件进行中译英"""
    parser = argparse.ArgumentParser(description="Translate Chinese to English")
    parser.add_argument("--text", type=str, default=None, help="待翻译中文（空格分词）")
    parser.add_argument("--input-file", type=str, default=None, help="每行一句中文")
    parser.add_argument("--checkpoint", type=str, default="outputs/nmt_best.pth")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=str, default=None, help="输出文件路径")
    args = parser.parse_args()

    cfg = Config()
    device = get_device(f"cuda:{args.gpu}" if torch.cuda.is_available() else None)
    ckpt_path = Path(__file__).resolve().parent / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    src_vocab = Vocab(cfg)
    src_vocab.token2id = ckpt["src_vocab"]
    src_vocab.id2token = {v: k for k, v in src_vocab.token2id.items()}
    tgt_vocab = Vocab(cfg)
    tgt_vocab.token2id = ckpt["tgt_vocab"]
    tgt_vocab.id2token = {v: k for k, v in tgt_vocab.token2id.items()}

    model = TransformerNMT(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
    ).to(device)
    model.load_state_dict(ckpt["model"])

    if args.text:
        sents = [args.text]
    elif args.input_file:
        sents = load_chinese_lines(Path(args.input_file))
    else:
        sents = ["中国 要 融入 世界 经济 。"]

    hyps = translate_sentences(model, sents, src_vocab, tgt_vocab, cfg, device)
    lines = [" ".join(h) for h in hyps]

    if args.output:
        Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {len(lines)} lines to {args.output}")
    else:
        for zh, en in zip(sents, lines):
            print(f"ZH: {zh}")
            print(f"EN: {en}\n")


if __name__ == "__main__":
    main()
