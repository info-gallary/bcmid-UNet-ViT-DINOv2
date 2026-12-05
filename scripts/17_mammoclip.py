"""Load the Mammo-CLIP checkpoint with torch's weights-only unpickler, allowlisting only the data-container
classes it references, print its image-encoder config and keys, and save the image-encoder weights as safetensors."""
import collections
import json
import sys
import typing

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
allowed = [ListConfig, DictConfig, Metadata, ContainerMetadata, AnyNode, typing.Any, list, int, dict,
           collections.defaultdict]
with torch.serialization.safe_globals(allowed):
    ck = torch.load(src, map_location="cpu", weights_only=True)
print("keys:", list(ck))
cfg = ck.get("config")
if cfg is not None:
    c = OmegaConf.to_container(cfg, resolve=False) if isinstance(cfg, (DictConfig, ListConfig)) else cfg
    print("image_encoder:", json.dumps(c.get("model", {}).get("image_encoder"), default=str))
    for k in ("data_train", "data_valid", "transform", "base"):
        if k in c:
            print(k, json.dumps(c[k], default=str)[:900])
sd = ck["model"]
enc = {k[len("image_encoder."):]: v.contiguous() for k, v in sd.items() if k.startswith("image_encoder.")}
print(len(sd), "tensors;", len(enc), "image-encoder tensors; first:", list(enc)[:4], "last:", list(enc)[-3:])
save_file(enc, dst)
print("saved", dst)
