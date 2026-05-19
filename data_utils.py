"""
数据加载、词表构建与 DataLoader
功能：读取 NiuTrans 平行语料，构造中英词表与批数据
"""
import json
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from config import Config


class Vocab:
    """词表：特殊符号 + 按词频截断的常用词"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.token2id = {
            cfg.pad_token: 0,
            cfg.bos_token: 1,
            cfg.eos_token: 2,
            cfg.unk_token: 3,
        }
        self.id2token = {v: k for k, v in self.token2id.items()}

    def __len__(self):
        return len(self.token2id)

    def build(self, sentences: list[str]):
        """从句子列表统计词频并构建词表"""
        counter = Counter()
        for sent in sentences:
            counter.update(sent.split())
        for word, freq in counter.most_common():
            if freq < self.cfg.min_freq:
                break
            if word in self.token2id:
                continue
            if len(self.token2id) >= self.cfg.max_vocab:
                break
            idx = len(self.token2id)
            self.token2id[word] = idx
            self.id2token[idx] = word

    def encode(self, sentence: str, max_len: int) -> list[int]:
        """将句子编码为 id 序列，并截断/填充到固定长度（含 BOS/EOS）"""
        tokens = sentence.strip().split()
        ids = [self.token2id[self.cfg.bos_token]]
        for t in tokens:
            ids.append(self.token2id.get(t, self.token2id[self.cfg.unk_token]))
        ids.append(self.token2id[self.cfg.eos_token])
        if len(ids) > max_len:
            ids = ids[: max_len - 1] + [self.token2id[self.cfg.eos_token]]
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> list[str]:
        """将 id 序列还原为词列表"""
        words = []
        for i in ids:
            if i == self.token2id[self.cfg.pad_token]:
                continue
            if stop_at_eos and i == self.token2id[self.cfg.eos_token]:
                break
            if i in (self.token2id[self.cfg.bos_token],):
                continue
            words.append(self.id2token.get(i, self.cfg.unk_token))
        return words

    def save(self, path: Path):
        path.write_text(json.dumps(self.token2id, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, cfg: Config):
        vocab = cls(cfg)
        vocab.token2id = json.loads(path.read_text(encoding="utf-8"))
        vocab.id2token = {int(v): k for k, v in vocab.token2id.items()}
        return vocab


def load_parallel_zh_en(zh_path: Path, en_path: Path) -> list[tuple[str, str]]:
    """读取平行语料，每行一句，行号对齐"""
    with zh_path.open(encoding="utf-8") as fz, en_path.open(encoding="utf-8") as fe:
        pairs = []
        for zh, en in zip(fz, fe):
            zh, en = zh.strip(), en.strip().lower()
            if zh and en:
                pairs.append((zh, en))
    return pairs


def load_interleaved_pairs(path: Path) -> list[tuple[str, str]]:
    """
    读取 Dev/Test Reference 等「中文、空行、英文」交错格式文件。
  """
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    pairs = []
    i = 0
    while i < len(lines):
        zh = lines[i]
        i += 1
        while i < len(lines) and not lines[i]:
            i += 1
        if i >= len(lines):
            break
        en = lines[i].lower()
        i += 1
        while i < len(lines) and not lines[i]:
            i += 1
        if zh:
            pairs.append((zh, en))
    return pairs


def load_chinese_lines(path: Path) -> list[str]:
    """读取仅含中文的测试集"""
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TranslationDataset(Dataset):
    """中英平行句对数据集"""

    def __init__(self, pairs: list[tuple[str, str]], src_vocab: Vocab, tgt_vocab: Vocab, max_len: int):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        zh, en = self.pairs[idx]
        src = torch.tensor(self.src_vocab.encode(zh, self.max_len), dtype=torch.long)
        tgt = torch.tensor(self.tgt_vocab.encode(en, self.max_len), dtype=torch.long)
        return src, tgt


def collate_batch(batch, pad_id: int = 0):
    """按 batch 动态 padding"""
    srcs, tgts = zip(*batch)
    src_pad = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
    tgt_pad = pad_sequence(tgts, batch_first=True, padding_value=pad_id)
    return src_pad, tgt_pad


def build_dataloaders(
    train_pairs,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    cfg: Config,
    val_pairs=None,
):
    """构建训练与验证 DataLoader"""
    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab, cfg.max_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=lambda b: collate_batch(b, pad_id=0),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = None
    if val_pairs:
        val_ds = TranslationDataset(val_pairs, src_vocab, tgt_vocab, cfg.max_len)
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=lambda b: collate_batch(b, pad_id=0),
            pin_memory=torch.cuda.is_available(),
        )
    return train_loader, val_loader


def prepare_data(cfg: Config):
    """
    加载数据并构建词表。
    Returns:
        train_pairs, dev_pairs, test_zh, test_refs, src_vocab, tgt_vocab
    """
    all_pairs = load_parallel_zh_en(cfg.train_zh, cfg.train_en)
    dev_pairs = load_interleaved_pairs(cfg.dev_file)
    test_zh = load_chinese_lines(cfg.test_zh)
    test_ref_pairs = load_interleaved_pairs(cfg.test_ref)
    test_refs = [[en.split()] for _, en in test_ref_pairs]

    src_vocab = Vocab(cfg)
    tgt_vocab = Vocab(cfg)
    src_vocab.build([zh for zh, _ in all_pairs])
    tgt_vocab.build([en for _, en in all_pairs])

    return all_pairs, dev_pairs, test_zh, test_refs, src_vocab, tgt_vocab
