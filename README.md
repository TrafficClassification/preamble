# Preamble-10M

Packet-stage and flow-stage checkpoints, the shared 3,000-entry BPE tokenizer, and a PyTorch loader for the Preamble-10M causal traffic decoder.

`stage1.safetensors` is the packet-stage checkpoint. `stage2.safetensors` is the flow-stage checkpoint used for downstream adaptation. See `MODEL_CARD.md` for the architecture, training steps, and file checksums. The raw XJTU capture is not included.

```sh
shasum -a 256 -c SHA256SUMS
python inference.py
```

Dependencies: PyTorch 2.4 or newer, safetensors, tokenizers, and NumPy.
