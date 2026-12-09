"""Load the two-stage backbone and, optionally, a released downstream LoRA head."""
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from tokenizers import Tokenizer
from backbone import Decoder

ROOT=Path(__file__).resolve().parent

def load_backbone(stage="stage2",device="cpu"):
    if stage not in ("stage1","stage2"):
        raise ValueError("Expected stage1 or stage2")
    net=Decoder()
    net.load_state_dict(load_file(str(ROOT/(stage+".safetensors"))),strict=True)
    return net.eval().to(device)

class AdaptedLinear(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,8,bias=False)
        self.b=nn.Linear(8,base.out_features,bias=False)
    def forward(self,x):
        return self.base(x)+2*self.b(self.a(x))

def load_classifier(result_folder,device="cpu"):
    folder=Path(result_folder)
    record=json.loads((folder/"result.json").read_text())
    config=json.loads((ROOT/"config.json").read_text())
    assert record["method"]=="lora" and record["base_sha256"]==config["stage2"]["source_sha256"]
    wrapper=nn.Module()
    wrapper.net=load_backbone("stage2")
    wrapper.net.requires_grad_(False)
    for layer in wrapper.net.blocks:
        for name in ("qkv","out","up","down"):
            setattr(layer,name,AdaptedLinear(getattr(layer,name)))
    wrapper.head=nn.Linear(448,len(record["classes"]),bias=False)
    state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    assert set(state)=={n for n,p in wrapper.named_parameters() if p.requires_grad}
    wrapper.load_state_dict(state,strict=False)
    return wrapper.eval().to(device),record["classes"]

@torch.inference_mode()
def encode(net,packet_prefix,tokenizer=None):
    """packet_prefix is the concatenation of at most the first four packet views."""
    tok=tokenizer or Tokenizer.from_file(str(ROOT/"tokenizer.json"))
    ids=tok.encode(packet_prefix[:512].decode("latin1"),add_special_tokens=False).ids
    if not ids:
        raise ValueError("An observed prefix is required")
    device=next(net.parameters()).device
    x=torch.tensor([ids],device=device)
    with torch.autocast(device.type,dtype=torch.bfloat16):
        return net(x)[:,-1].float()

@torch.inference_mode()
def classify(model,classes,packet_prefix,tokenizer=None):
    h=encode(model.net,packet_prefix,tokenizer)
    with torch.autocast(h.device.type,dtype=torch.bfloat16):
        scores=model.head(h.to(torch.bfloat16)).float()
    return classes[int(scores.argmax())]

if __name__=="__main__":
    tok=Tokenizer.from_file(str(ROOT/"tokenizer.json"))
    net=load_backbone()
    features=encode(net,bytes(range(64)),tok)
    assert features.shape==(1,448) and torch.isfinite(features).all()
    print("stage2 backbone loaded; output shape",tuple(features.shape))
