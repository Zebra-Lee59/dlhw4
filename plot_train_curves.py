"""
根据 train_history.json 绘制 Transformer 机器翻译训练曲线
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / "outputs" / "train_history.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(data["history"])
    test_bleu = data.get("test_bleu")
    out = root / "outputs" / "train_curves.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(df["epoch"], df["train_loss"], "o-", label="Train Loss", linewidth=2, markersize=6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.set_xticks(df["epoch"])
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(df["epoch"], df["dev_bleu"], "s-", color="tab:orange", label="Dev BLEU-4", linewidth=2, markersize=6)
    ax.axhline(14, color="gray", linestyle="--", alpha=0.7, label="Target > 14")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BLEU-4")
    ax.set_title("Validation BLEU-4")
    ax.set_xticks(df["epoch"])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    if test_bleu is not None:
        ax.annotate(f"Test BLEU={test_bleu:.2f}", xy=(0.02, 0.98), xycoords="axes fraction",
                    va="top", fontsize=9, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.suptitle("Transformer Zh-En NMT — Training Progress", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
