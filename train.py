"""
实验四：Transformer 神经机器翻译 - 训练与评估脚本
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from bleu_utils import corpus_bleu4
from config import Config
from data_utils import build_dataloaders, prepare_data
from model import TransformerNMT
from translate import translate_sentences
from utils import get_device


class WarmupScheduler:
    """Transformer 常用：warmup 后按步数反平方根衰减"""

    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = (self.d_model ** -0.5) * min(
            self.step_num ** -0.5,
            self.step_num * (self.warmup_steps ** -1.5),
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, grad_clip):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_bleu(model, pairs, src_vocab, tgt_vocab, cfg, device, batch_size=32):
    zh_sents = [zh for zh, _ in pairs]
    ref_tokens = [en.split() for _, en in pairs]
    hyp_tokens = translate_sentences(model, zh_sents, src_vocab, tgt_vocab, cfg, device, batch_size)
    return corpus_bleu4(hyp_tokens, [[r] for r in ref_tokens])


def main():
    parser = argparse.ArgumentParser(description="Train Transformer NMT zh->en")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    device = get_device(f"cuda:{args.gpu}" if torch.cuda.is_available() else None)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")

    all_pairs, dev_pairs, test_zh, test_refs, src_vocab, tgt_vocab = prepare_data(cfg)
    print(f"Train: {len(all_pairs)}, Dev: {len(dev_pairs)}, Test: {len(test_zh)}")
    print(f"Vocab zh={len(src_vocab)}, en={len(tgt_vocab)}")

    src_vocab.save(cfg.output_dir / "vocab.zh.json")
    tgt_vocab.save(cfg.output_dir / "vocab.en.json")

    train_loader, _ = build_dataloaders(all_pairs, src_vocab, tgt_vocab, cfg, None)

    model = TransformerNMT(
        len(src_vocab), len(tgt_vocab),
        cfg.d_model, cfg.nhead,
        cfg.num_encoder_layers, cfg.num_decoder_layers,
        cfg.dim_feedforward, cfg.dropout, cfg.max_len,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer, cfg.d_model, cfg.warmup_steps)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    best_bleu = 0.0
    history = []

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, cfg.grad_clip
        )
        dev_bleu = evaluate_bleu(model, dev_pairs, src_vocab, tgt_vocab, cfg, device)
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        record = {"epoch": epoch, "train_loss": train_loss, "dev_bleu": dev_bleu, "lr": lr, "seconds": elapsed}
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | loss {train_loss:.4f} | dev BLEU {dev_bleu:.2f} | "
            f"lr {lr:.2e} | {elapsed:.1f}s"
        )

        # 打印一条样例，便于观察是否仍坍缩
        if epoch == 1 or epoch % 5 == 0:
            zh0, en0 = dev_pairs[0]
            hyp0 = translate_sentences(model, [zh0], src_vocab, tgt_vocab, cfg, device)[0]
            print(f"  sample: {' '.join(hyp0[:20])} ...")
            print(f"  ref   : {en0[:80]}...")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "src_vocab": src_vocab.token2id,
            "tgt_vocab": tgt_vocab.token2id,
        }
        torch.save(ckpt, cfg.output_dir / "nmt_last.pth")
        if dev_bleu > best_bleu:
            best_bleu = dev_bleu
            torch.save(ckpt, cfg.output_dir / "nmt_best.pth")
            print(f"  -> saved best (dev BLEU={best_bleu:.2f})")

    best_ckpt = torch.load(cfg.output_dir / "nmt_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_hyps = translate_sentences(model, test_zh, src_vocab, tgt_vocab, cfg, device)
    test_bleu = corpus_bleu4(test_hyps, test_refs)
    print(f"\nTest BLEU-4: {test_bleu:.2f} (target > {cfg.bleu_target})")

    with open(cfg.output_dir / "test_predictions.txt", "w", encoding="utf-8") as f:
        for tokens in test_hyps:
            f.write(" ".join(tokens) + "\n")
    with open(cfg.output_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "test_bleu": test_bleu}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
