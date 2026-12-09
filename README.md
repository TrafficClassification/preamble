# Preamble

Preamble is a family of causal decoders for network traffic classification. A model reads bytes in arrival order and is pretrained by next-token prediction, first inside a packet and then across packets in a flow. Downstream classification reads the hidden state of the last visible token.

This repository contains the Preamble-10M checkpoints, the shared tokenizer, a PyTorch loader, and the training loop used for that model. The other four sizes are on the Hugging Face model page.

| | |
|---|---|
| Weights, all five sizes | https://huggingface.co/Kangshiqi/preamble |
| This repository | https://github.com/TrafficClassification/preamble |

The pretraining corpus is not released.

## What is in this repository

| File | Role |
|---|---|
| `stage1.safetensors` | Packet-stage checkpoint, selected at step 264,000 |
| `stage2.safetensors` | Flow-stage checkpoint, selected at step 620,000. Downstream adaptation starts here |
| `tokenizer.json` | Shared 3,000-entry byte-pair tokenizer |
| `config.json` | Architecture, training steps, and file checksums |
| `backbone.py` | Causal decoder used by the 10M checkpoints |
| `inference.py` | Loads a backbone and, given an external adapter directory, a LoRA classifier |
| `reproduce/` | Training loop, held-out row indices, and the cache check |
| `SHA256SUMS` | Checksums for the files above |
| `MODEL_CARD.md` | Same release, with the training record in Chinese |

The 1M, 3M, 25M, and 64M checkpoints are not in this Git repository. Each of those files for 25M and 64M is larger than GitHub's 100 MB file limit. Download them from the Hugging Face repository, under `1M/`, `3M/`, `25M/`, and `64M/`. The files at the root of that repository are the same Preamble-10M weights as here.

Task-specific LoRA adapters are not included. `load_classifier` expects a directory that contains `best.pt` and `result.json` from a finished adaptation run.

## Preamble-10M

The released backbone has 9,949,888 parameters.

| | |
|---|---|
| Layers | 4 |
| Width | 448 |
| Query heads / key-value heads | 14 / 7 |
| Head dimension | 32 |
| Feed-forward width | 1,152 |
| Vocabulary | 3,000 byte-pair tokens |
| Position encoding | Rotary, base 1,000,000 |
| Normalization | RMSNorm |
| Feed-forward | Gated, SiLU |
| Context | 1,024 tokens |
| Embedding | Tied to the output projection |

Both stages use the same next-token objective. Padding tokens are excluded from the loss. The packet stage trains on each packet as its own sequence, with windows of up to 64 tokens, so a prediction depends only on earlier bytes of that packet. It uses 8,519,540 packet records, learning rate `4e-4`, and the checkpoint at step 264,000 (validation NLL 2.0449). The flow stage starts from that checkpoint, concatenates packets in capture order, and extends the window to 1,024 tokens. It uses 2,241,633 flows, learning rate `5e-5`, and the checkpoint at step 620,000 (validation NLL 0.5709). Training uses seed 42.

For classification, the flow-stage weights stay frozen. Rank-8 LoRA is applied to the attention input and output projections and to the two feed-forward projections, with scaling `alpha/r = 16/8`. The linear head reads the last visible token and is initialized from the embeddings of the task's label tokens. A six-class head has 213,632 trainable parameters. A ten-class head has 215,424.

The loader uses the first 512 bytes of the packet prefix. Bytes are decoded as Latin-1 and passed to the tokenizer without added special tokens. The returned vector is the hidden state at the last token, with shape `1 x 448` for this model.

## Other sizes

All five models share the tokenizer and the block design. Depth and width are in each size's `config.json` on Hugging Face. The flow-stage step is the checkpoint used for downstream adaptation.

| Size | Parameters | Layers x width | Packet step | Flow step |
|---|---:|---|---:|---:|
| 1M | 999,808 | 4 x 128 | 142,000 | 616,000 |
| 3M | 3,523,072 | 4 x 256 | 172,000 | 904,000 |
| 10M | 9,949,888 | 4 x 448 | 264,000 | 620,000 |
| 25M | 26,122,624 | 7 x 576 | 190,000 | 538,000 |
| 64M | 64,252,288 | 10 x 768 | 244,000 | 544,000 |

`backbone.py` instantiates the 10M model. Loading another size requires the depth, width, and head counts in that size's config.

## Use

Requirements: Python 3, PyTorch 2.4 or newer, `safetensors`, `tokenizers`, and NumPy.

```sh
shasum -a 256 -c SHA256SUMS
python inference.py
```

The second command loads `stage2.safetensors` and checks that a 64-byte prefix encodes to a finite vector of shape `(1, 448)`.

```python
from inference import load_backbone, encode

net = load_backbone("stage2", device="cpu")
hidden = encode(net, bytes(range(64)))  # 1 x 448
```

`encode` accepts the bytes of the observed prefix. A downstream classifier is loaded separately:

```python
from inference import load_classifier, classify

model, classes = load_classifier("runs/vpn6/lora/seed0", device="cpu")
label = classify(model, classes, packet_prefix)
```

The adapter directory is not part of this release. Its `result.json` must record `method` as `lora`, and `base_sha256` must equal `config.json` field `stage2.source_sha256`.

## Reproduction

`reproduce/pretrain.py` reruns the 10M optimization from fingerprinted token arrays, not from raw packets. It expects `stage1_train.bin` and `stage2_train.bin` in the directory passed as `--corpus`, checks the SHA-256 values stored in `config.json`, and then trains on a CUDA device with seed 42.

```sh
python reproduce/pretrain.py --corpus /path/to/token_cache --output /path/to/run
```

Those token caches, and the raw pretraining capture, are not in this repository.

## Checksums

`SHA256SUMS` covers every file shipped in the 10M package except this README. The weight checksums are also stored in `config.json` under `safetensors_sha256`.
