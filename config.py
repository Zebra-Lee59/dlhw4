"""
实验四：Transformer 神经机器翻译 - 全局配置
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_root: Path = Path(__file__).resolve().parent / "data" / "sample-submission-version"
    output_dir: Path = Path(__file__).resolve().parent / "outputs"

    train_zh: Path = data_root / "TM-training-set" / "chinese.txt"
    train_en: Path = data_root / "TM-training-set" / "english.txt"
    dev_file: Path = data_root / "Dev-set" / "Niu.dev.txt"
    test_zh: Path = data_root / "Test-set" / "Niu.test.txt"
    test_ref: Path = data_root / "Reference-for-evaluation" / "Niu.test.reference"

    pad_token: str = "<pad>"
    bos_token: str = "<s>"
    eos_token: str = "</s>"
    unk_token: str = "<unk>"

    max_vocab: int = 20000
    min_freq: int = 2
    max_len: int = 80

    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.2

    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 30
    lr: float = 3e-4
    warmup_steps: int = 4000
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    grad_clip: float = 1.0

    max_decode_len: int = 80
    repetition_penalty: float = 1.2

    bleu_target: float = 14.0
    eval_every: int = 1
