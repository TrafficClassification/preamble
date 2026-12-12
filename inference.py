"""Preamble-10M feature extraction and optional last-token LoRA classification."""
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from tokenizers import Tokenizer

from backbone import Decoder

ROOT = Path(__file__).resolve().parent
_PROJECTIONS = ("qkv", "out", "up", "down")


def load_backbone(stage="stage2", device="cpu"):
    if stage not in ("stage1", "stage2"):
        raise ValueError("Expected stage1 or stage2")
    net = Decoder()
    net.load_state_dict(load_file(str(ROOT / (stage + ".safetensors"))), strict=True)
    return net.eval().to(device)


class AdaptedLinear(nn.Module):
    scale = 2.0  # alpha / rank = 16 / 8

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 8, bias=False)
        self.b = nn.Linear(8, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.scale * self.b(self.a(x))


class _Classifier(nn.Module):
    def forward(self, tokens, lengths):
        hidden = self.net(tokens)
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        return self.head(hidden[rows, lengths - 1])


@torch.no_grad()
def merge_lora_(model):
    """Fold a Preamble classifier's adapters into its FP32 projections in place.

    Call before constructing a runner. Repeated calls on a merged model are no-ops.
    To keep the original classifier available, load a second copy instead.
    """
    if model.training:
        raise ValueError("Call eval() before merging LoRA for inference")
    layers = [(block, name, getattr(block, name))
              for block in model.net.blocks for name in _PROJECTIONS]
    if all(isinstance(layer, nn.Linear) for _, _, layer in layers):
        return model
    if not all(isinstance(layer, AdaptedLinear) for _, _, layer in layers):
        raise ValueError("Expected a complete set of Preamble LoRA projections")
    if any(p.dtype != torch.float32 for _, _, layer in layers for p in layer.parameters()):
        raise ValueError("Merge FP32 weights before casting for inference")
    with torch.autocast(model.head.weight.device.type, enabled=False):
        for block, name, layer in layers:
            layer.base.weight.addmm_(layer.b.weight, layer.a.weight, alpha=layer.scale)
            setattr(block, name, layer.base)
    return model


def load_classifier(result_folder, device="cpu", *, merge_lora=False):
    """Load a local last-token adapter and classification head for stage2."""
    folder = Path(result_folder)
    record = json.loads((folder / "result.json").read_text())
    config = json.loads((ROOT / "config.json").read_text())
    if record["method"] != "lora" or record["base_sha256"] != config["stage2"]["source_sha256"]:
        raise ValueError("Expected a LoRA adapter trained on this stage2 backbone")
    model = _Classifier()
    model.net = load_backbone("stage2")
    model.net.requires_grad_(False)
    for block in model.net.blocks:
        for name in _PROJECTIONS:
            setattr(block, name, AdaptedLinear(getattr(block, name)))
    model.head = nn.Linear(448, len(record["classes"]), bias=False)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Expected only the 16 LoRA pairs and classification head")
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    if merge_lora:
        merge_lora_(model)
    return model, record["classes"]


@torch.inference_mode()
def encode(net, packet_prefix, tokenizer=None):
    """packet_prefix concatenates at most the first four packets in capture order."""
    tok = tokenizer or Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    ids = tok.encode(packet_prefix[:512].decode("latin1"), add_special_tokens=False).ids
    if not ids:
        raise ValueError("An observed prefix is required")
    device = next(net.parameters()).device
    x = torch.tensor([ids], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        return net(x)[:, -1].float()


@torch.inference_mode()
def classify(model, classes, packet_prefix, tokenizer=None):
    h = encode(model.net, packet_prefix, tokenizer)
    with torch.autocast(h.device.type, dtype=torch.bfloat16):
        scores = model.head(h.to(torch.bfloat16)).float()
    return classes[int(scores.argmax())]


def _predict(model, tokens, lengths):
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, cache_enabled=False):
        return model(tokens, lengths).argmax(1)


class _Replay:
    """One graph and its stable input and output addresses for a fixed shape."""

    def __init__(self, model, tokens, lengths, stream):
        self.tokens = tokens.contiguous().clone()
        self.lengths = lengths.contiguous().clone()
        side = torch.cuda.Stream(device=tokens.device)
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                _predict(model, self.tokens, self.lengths)
        stream.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.labels = _predict(model, self.tokens, self.lengths)

    def __call__(self, tokens, lengths):
        self.tokens.copy_(tokens)
        self.lengths.copy_(lengths)
        self.graph.replay()
        # A subsequent replay writes into the same output buffer.
        return self.labels.clone()


class ClassifierRunner:
    """Batched last-token classifier. Use one runner per worker and CUDA stream.

    Keep the model in eval mode and do not change its weights, dtype or device
    while using a runner. Graphs are captured lazily for batches of 1 or 32.
    Other sizes, including partial final batches, use eager execution.
    """

    def __init__(self, model, classes, *, use_cuda_graphs=False, tokenizer=None):
        if model.training or len(classes) != model.head.out_features:
            raise ValueError("Pass the eval model and labels returned by load_classifier")
        self.model = model
        self.classes = tuple(classes)
        self.device = model.head.weight.device
        self.use_cuda_graphs = use_cuda_graphs
        self._graphs = {}
        self._stream = None
        if use_cuda_graphs:
            if self.device.type != "cuda":
                raise ValueError("CUDA Graph replay requires a CUDA classifier")
            with torch.cuda.device(self.device):
                self._stream = torch.cuda.current_stream()
        self.tokenizer = tokenizer or Tokenizer.from_file(str(ROOT / "tokenizer.json"))

    @torch.inference_mode()
    def predict_ids(self, tokens, lengths):
        """Return class indices on device for trusted, right-padded int64 inputs.

        tokens has shape [B, T] with T <= 512. Each of the B valid lengths must
        be in [1, T]. Callers supplying tensors must enforce valid values before
        transfer to avoid synchronizing the GPU here. For raw bytes use classify().
        """
        if tokens.ndim != 2 or not tokens.shape[0] or not 1 <= tokens.shape[1] <= 512:
            raise ValueError("Expected a nonempty token matrix of width <= 512")
        if lengths.shape != (tokens.shape[0],):
            raise ValueError("Expected one valid length per flow")
        if any(t.device != self.device or t.dtype != torch.long for t in (tokens, lengths)):
            raise ValueError("Use int64 tensors on the classifier device")
        if not self.use_cuda_graphs or tokens.shape[0] not in (1, 32):
            return _predict(self.model, tokens, lengths)
        with torch.cuda.device(self.device):
            if torch.cuda.current_stream() != self._stream:
                raise RuntimeError("Construct a separate ClassifierRunner on this CUDA stream")
            pad = (-tokens.shape[1]) % 32
            if pad:
                tokens = nn.functional.pad(tokens, (0, pad))
            key = tuple(tokens.shape)
            if key not in self._graphs:
                self._graphs[key] = _Replay(self.model, tokens, lengths, self._stream)
            return self._graphs[key](tokens, lengths)

    @torch.inference_mode()
    def classify(self, prefixes, *, batch_size=32, sort_by_length=False):
        """Classify a sequence of byte prefixes, returning labels in input order."""
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        texts = [prefix[:512].decode("latin1") for prefix in prefixes]
        if not texts:
            return []
        encodings = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        ids = [item.ids for item in encodings]
        if any(not row for row in ids):
            raise ValueError("Every prefix must contain at least one token")
        order = list(range(len(ids)))
        if sort_by_length:
            order.sort(key=lambda i: len(ids[i]))
        labels = [None] * len(ids)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            lengths = [len(ids[i]) for i in indices]
            width = max(lengths)
            padded = [ids[i] + [0] * (width - len(ids[i])) for i in indices]
            predictions = self.predict_ids(
                torch.tensor(padded, dtype=torch.long, device=self.device),
                torch.tensor(lengths, dtype=torch.long, device=self.device),
            )
            for i, label in zip(indices, predictions.tolist()):
                labels[i] = self.classes[label]
        return labels


if __name__ == "__main__":
    net = load_backbone()
    features = encode(net, bytes(range(64)))
    assert features.shape == (1, 448) and torch.isfinite(features).all()
    print("stage2 backbone loaded; output shape", tuple(features.shape))
