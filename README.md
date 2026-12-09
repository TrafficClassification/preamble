# Preamble

**A family of causal decoders for network traffic. They read bytes in the order packets arrive.**

Pretraining is next-token prediction: first within a packet, then across the packets of a flow. Classification uses the hidden state of the last token the model has seen. Five sizes, from 1M to 64M parameters, share one 3,000-token byte-pair vocabulary. Preamble-10M is the released working model. It adapts with LoRA, updating fewer than 216,000 parameters.

| | |
|---|---|
| All five checkpoints and the tokenizer | [huggingface.co/Kangshiqi/preamble](https://huggingface.co/Kangshiqi/preamble) |
| This repository: 10M weights, loader, training loop | [github.com/TrafficClassification/preamble](https://github.com/TrafficClassification/preamble) |

The pretraining corpus is not part of the release.

## Models

| Model | Parameters | Layers × width | Packet checkpoint | Flow checkpoint | Where |
|---|---:|---|---:|---:|---|
| Preamble-1M | 999,808 | 4 × 128 | 142,000 | 616,000 | [`1M/`](https://huggingface.co/Kangshiqi/preamble/tree/main/1M) |
| Preamble-3M | 3,523,072 | 4 × 256 | 172,000 | 904,000 | [`3M/`](https://huggingface.co/Kangshiqi/preamble/tree/main/3M) |
| **Preamble-10M** | **9,949,888** | **4 × 448** | **264,000** | **620,000** | this repository, and the Hub root |
| Preamble-25M | 26,122,624 | 7 × 576 | 190,000 | 538,000 | [`25M/`](https://huggingface.co/Kangshiqi/preamble/tree/main/25M) |
| Preamble-64M | 64,252,288 | 10 × 768 | 244,000 | 544,000 | [`64M/`](https://huggingface.co/Kangshiqi/preamble/tree/main/64M) |

The flow-stage checkpoint is the one used for classification. Preamble-25M and Preamble-64M are on Hugging Face only: a single file exceeds GitHub's 100 MB limit.

## Reported results

Same observation window for every method: at most four packets and 512 bytes. Scores are macro-F1, averaged over three supervised seeds. Preamble-10M is compared with the same architecture trained from scratch and with ten external classifiers.

| | |
|---|---|
| Against training from scratch | Higher on all four archived tasks. The gap grows on naturally short flows, by 7.3 points on USTC Malware and 4.9 on CTU-13 |
| Full-flow columns | YaTC, TrafficFormer, or SAM leads individual tasks. Preamble-10M is not the highest entry in those columns |
| Cost | 7.8× the batched throughput of ET-BERT and TrafficFormer. Single-flow latency 4.28 ms, against 10.25 ms for YaTC |
| Trainable parameters | 213,632 on a six-class task and 215,424 on a ten-class task. The backbone stays frozen |
| Scaling | At 538,000 flow updates, validation loss falls from 0.758 at 1M to 0.503 at 64M. Preamble-64M has the highest four-task full-flow mean and leads the five pretrained sizes on three cross-environment tasks |

## Quick start

PyTorch 2.4 or newer, `safetensors`, `tokenizers`, and NumPy.

```sh
git clone https://github.com/TrafficClassification/preamble.git
cd preamble
shasum -a 256 -c SHA256SUMS
python inference.py
```

`python inference.py` loads `stage2.safetensors` and checks that a 64-byte prefix returns a finite vector of shape `(1, 448)`.

```python
from inference import load_backbone, encode

net = load_backbone("stage2", device="cpu")
hidden = encode(net, packet_prefix)  # 1 x 448, last visible token
```

`packet_prefix` is the raw bytes of the observed flow, truncated to 512 bytes inside the loader. Bytes are decoded as Latin-1. The tokenizer adds no special tokens.

A LoRA classifier is a separate directory containing `best.pt` and `result.json`. Those adapters are not in this release.

```python
from inference import load_classifier, classify

model, classes = load_classifier("runs/vpn6/lora/seed0", device="cpu")
label = classify(model, classes, packet_prefix)
```

`result.json` must set `method` to `lora`, and `base_sha256` must match `stage2.source_sha256` in `config.json`.

## Specification

Preamble-10M is a causal Transformer. The input embedding is tied to the output projection. Each block uses rotary positions, RMSNorm, and a gated SiLU feed-forward. Attention is grouped-query: 14 query heads and 7 key-value heads, head dimension 32.

| | Packet stage | Flow stage |
|---|---|---|
| Objective | Next token, conditioned only on earlier tokens | Same objective |
| Sequence | One packet, up to 64 tokens | Packets of one flow, in capture order, up to 1,024 tokens |
| Records | 8,519,540 | 2,241,633, initialized from the selected packet checkpoint |
| Learning rate | 4e-4 | 5e-5 |
| Selected step | 264,000 | 620,000 |
| Validation NLL | 2.0449 | 0.5709 |

Seed 42. Padding tokens are not in the loss. A later packet never enters the condition of an earlier prediction.

Downstream, the flow-stage model is frozen. Rank-8 LoRA, with scaling `α/r = 16/8`, is applied to the attention input and output projections and to the two feed-forward projections. The classification head reads the last visible token and is initialized from the label-token embeddings.

The other four sizes use this block and the same tokenizer. `backbone.py` builds the 10M model. Loading another size means taking its depth, width, and head counts from that size's `config.json`.

## Layout

| Path | Contents |
|---|---|
| `stage1.safetensors`, `stage2.safetensors` | Preamble-10M |
| `tokenizer.json` | Shared vocabulary |
| `config.json` | Architecture, selected steps, checksums |
| `backbone.py`, `inference.py` | Model and loader |
| `reproduce/` | The 10M training loop and the held-out row indices |
| `SHA256SUMS` | Checksum of every packaged file except this README |
| `MODEL_CARD.md` | The same 10M record, in Chinese |

## Training again

`reproduce/pretrain.py` continues from token arrays, not from raw packets. It checks `stage1_train.bin` and `stage2_train.bin` against the SHA-256 values in `config.json`, then trains on CUDA with seed 42.

```sh
python reproduce/pretrain.py --corpus /path/to/token_cache --output /path/to/run
```

The token caches and the raw capture are not released.
