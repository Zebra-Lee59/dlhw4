# 实验四：基于 Transformer 的神经机器翻译

中→英机器翻译，数据来自 NiuTrans 样例语料（`sample.tar.gz`）。

## 环境

```bash
conda activate unsloth
cd deeplearning_homework/translate
# 解压数据（若尚未解压）
mkdir -p data && tar -xzf sample.tar.gz --no-same-owner -C data
```

## 训练（GPU）

```bash
# 使用 GPU0
python train.py --gpu 0

# 使用 GPU1
CUDA_VISIBLE_DEVICES=1 python train.py --gpu 0
```

训练结束后在 `outputs/` 生成：
- `nmt_best.pth`：验证集 BLEU 最高的模型
- `vocab.zh.json` / `vocab.en.json`：词表
- `test_predictions.txt`：测试集翻译结果
- `train_history.json`：训练日志与测试 BLEU

## 翻译

```bash
python translate.py --text "中国 要 融入 世界 经济 。"
python translate.py --input-file data/sample-submission-version/Test-set/Niu.test.txt --output outputs/pred.txt
```

## 模型结构

- **Encoder-Decoder Transformer**（4 层编码器 + 4 层解码器）
- 中文为源语言，英文为目标语言
- 特殊符号：`<pad>` `<s>` `</s>` `<unk>`

## 评估

实验要求测试集 **BLEU-4 > 14**。训练脚本结束时会自动在测试集上计算 BLEU。

## 文件说明

| 文件 | 说明 |
|------|------|
| `config.py` | 超参数 |
| `data_utils.py` | 数据与词表 |
| `model.py` | TransformerNMT |
| `bleu_utils.py` | BLEU-4 计算 |
| `train.py` | 训练与评估 |
| `translate.py` | 推理 |
