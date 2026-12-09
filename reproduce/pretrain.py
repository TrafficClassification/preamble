"""Run the original two-stage optimization from the fingerprinted token arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from full_training import train_full
from model10 import Decoder,buckets,next_token_loss,save,save_json

def prepare(corpus,root,stage,config):
    shape,shape_len=(8520564,64) if stage=="stage1" else (2242145,1024)
    raw=corpus/(stage+"_train.bin")
    with raw.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==config[stage]["source_corpus_sha256"]
    x=np.memmap(raw,mode="r",dtype="<i4",shape=(shape,shape_len))
    ids=np.load(Path(__file__).with_name(stage+"_heldout_ids.npy"))
    a=np.lib.format.open_memmap(root/(stage+".npy"),mode="w+",dtype="i2",shape=x.shape)
    lengths=np.empty(shape,np.uint16)
    for i in range(0,shape,4096):
        chunk=x[i:i+4096]
        assert chunk.min()>=0 and chunk.max()<config["vocab_size"]
        n=(chunk!=0).sum(1)
        assert np.all((chunk!=0)==(np.arange(shape_len)<n[:,None]))
        a[i:i+len(chunk)]=chunk
        lengths[i:i+len(chunk)]=n
    a.flush()
    np.save(root/(stage+"_lengths.npy"),lengths)
    held=root/"baseline_inputs"
    held.mkdir(exist_ok=True)
    np.savez(held/(stage+"_valid.npz"),ids=ids,tokens=a[ids])
    lengths[ids]=0
    assert (lengths>1).sum()==config[stage]["train_rows"]
    save_json(dict(source_sha256=config[stage]["source_corpus_sha256"],train_rows=int((lengths>1).sum()),
                   heldout_rows=len(ids),targets_per_pass=int(np.maximum(0,lengths.astype("i8")-1).sum())),
              root/(stage+".manifest.json"))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,required=True,help="Directory containing stage1_train.bin and stage2_train.bin")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    config=json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())
    torch.manual_seed(42)
    model=Decoder().cuda()
    for stage,lr in [("stage1",4e-4),("stage2",5e-5)]:
        if not (root/(stage+".manifest.json")).exists():
            prepare(args.corpus,root,stage,config)
        train_full(model,stage,lr,root,root,buckets,next_token_loss,save,save_json)
