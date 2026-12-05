"""Frozen foundation encoders and their cached image features.

Every image of both modalities is encoded once by each frozen encoder, clean and under several random
augmentations, and ultrasound frames with coloured overlays are encoded again with the overlays inpainted. The
latent-space models (latent.py) train only on these cached features, so several large encoders fit a 6 GB GPU.

Weights are read from local folders (~/bcmid_work/models, filled by tools/hf_fetch.py, or the torch hub cache);
nothing is downloaded here.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import paths
from .data import augment, load_tables

MODELS = paths.WORK / "models"
FEATURES = paths.WORK / "features"
TORCH_HUB = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Target size (H, W) in pixels for encoders that accept any size; rounded down to a multiple of the patch.
NATIVE_HW = {"MG": (640, 320), "US": (384, 512)}
GRID = {"MG": (8, 4), "US": (6, 8)}          # token grid pooled to this many regions, kept for the clean view

ENCODERS = {
    "dinov2_s": dict(kind="timm", name="vit_small_patch14_reg4_dinov2.lvd142m", hub=True),
    "dinov2_b": dict(kind="timm", name="vit_base_patch14_reg4_dinov2.lvd142m",
                     file=MODELS / "timm__vit_base_patch14_reg4_dinov2.lvd142m" / "model.safetensors"),
    "dinov2_l": dict(kind="timm", name="vit_large_patch14_reg4_dinov2.lvd142m",
                     file=MODELS / "timm__vit_large_patch14_reg4_dinov2.lvd142m" / "model.safetensors"),
    "dinov3_s": dict(kind="timm", name="vit_small_patch16_dinov3_qkvb",
                     file=TORCH_HUB / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", meta_ckpt=True),
    "dinov3_b": dict(kind="timm", name="vit_base_patch16_dinov3",
                     file=MODELS / "timm__vit_base_patch16_dinov3.lvd1689m" / "model.safetensors"),
    "dinov3_l": dict(kind="timm", name="vit_large_patch16_dinov3",
                     file=MODELS / "timm__vit_large_patch16_dinov3.lvd1689m" / "model.safetensors"),
    "rad_dino": dict(kind="hf_vit", dir=MODELS / "microsoft__rad-dino"),
    "biomedclip": dict(kind="open_clip", dir=MODELS / "microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
    "medsiglip": dict(kind="siglip", dir=MODELS / "google__medsiglip-448"),
    # Mammo-CLIP (Ghosh et al., MICCAI 2024; CC BY-NC-SA 4.0): EfficientNet-B2 image encoder trained contrastively on
    # screening mammograms and reports. The weights were exported from the released checkpoint with torch's
    # weights-only loader (scripts/17_mammoclip.py); trained on 1520x912 images, mean 0.3089, std 0.2505.
    "mammoclip_b2": dict(kind="effnet", arch="efficientnet-b2",
                         file=MODELS / "shawn24__Mammo-CLIP" / "image_encoder_b2.safetensors",
                         mean=0.3089279, std=0.25053555408335154, hw={"MG": (896, 448), "US": (480, 640)}),
}


def available():
    """Encoders whose weights are on disk."""
    out = []
    for k, c in ENCODERS.items():
        p = c.get("file") or c.get("dir")
        if c.get("hub") or (p and Path(p).exists() and (Path(p).is_file() or any(Path(p).glob("*.safetensors"))
                                                          or any(Path(p).glob("*.bin")))):
            out.append(k)
    return out


class Encoder(torch.nn.Module):
    """Uniform wrapper: (N,1,H,W) grey images in [0,1] -> dict of pooled, mean-token, grid and joint embeddings."""

    def __init__(self, key, device):
        super().__init__()
        c = ENCODERS[key]
        self.key, self.kind, self.dev = key, c["kind"], device
        self.square = None                       # fixed square input size, or None for any size
        mean, std = IMAGENET
        if self.kind == "timm":
            import timm
            kw = dict(num_classes=0, dynamic_img_size=True)
            if c.get("hub"):
                self.net = timm.create_model(c["name"], pretrained=True, **kw)
            else:
                self.net = timm.create_model(c["name"], pretrained=False, **kw)
                if c.get("meta_ckpt"):
                    from timm.models import eva
                    sd = eva.checkpoint_filter_fn(torch.load(c["file"], map_location="cpu"), self.net)
                else:
                    from safetensors.torch import load_file
                    sd = load_file(c["file"])
                self.net.load_state_dict(sd, strict=True)
            self.patch = self.net.patch_embed.patch_size[0]
            self.prefix = self.net.num_prefix_tokens
            mean, std = self.net.pretrained_cfg.get("mean", mean), self.net.pretrained_cfg.get("std", std)
        elif self.kind == "hf_vit":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(c["dir"])
            self.patch = self.net.config.patch_size
            self.prefix = 1 + getattr(self.net.config, "num_register_tokens", 0)
            pc = json.loads((Path(c["dir"]) / "preprocessor_config.json").read_text())
            mean, std = pc.get("image_mean", mean), pc.get("image_std", std)
        elif self.kind == "open_clip":
            import open_clip
            self.net, _, pre = open_clip.create_model_and_transforms(f"local-dir:{c['dir']}")
            self.square = self.net.visual.image_size[0] if isinstance(self.net.visual.image_size, tuple) \
                else self.net.visual.image_size
            norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
            mean, std = norm.mean, norm.std
            self.patch, self.prefix = 16, 1
        elif self.kind == "effnet":
            from efficientnet_pytorch import EfficientNet
            from safetensors.torch import load_file
            self.net = EfficientNet.from_name(c["arch"], num_classes=1)
            missing, unexpected = self.net.load_state_dict(load_file(c["file"]), strict=False)
            assert not [k for k in missing if not k.startswith("_fc")] and not unexpected, (missing, unexpected)
            mean, std = (c["mean"],) * 3, (c["std"],) * 3
            self.patch, self.prefix, self.hw = 32, 0, c["hw"]
        elif self.kind == "siglip":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(c["dir"], torch_dtype=torch.float16)
            pc = json.loads((Path(c["dir"]) / "preprocessor_config.json").read_text())
            mean, std = pc.get("image_mean", (0.5,) * 3), pc.get("image_std", (0.5,) * 3)
            sz = pc.get("size", {})
            self.square = sz.get("height", sz.get("shortest_edge", 448))
            self.patch, self.prefix = self.net.config.vision_config.patch_size, 0
        self.net = self.net.to(device).eval()
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def input_hw(self, modality):
        if self.square:
            return self.square, self.square
        h, w = getattr(self, "hw", NATIVE_HW)[modality]
        return h // self.patch * self.patch, w // self.patch * self.patch

    def prepare(self, x, modality):
        """Resize grey images to the encoder input (letterboxed for square encoders)."""
        H, W = self.input_hw(modality)
        if self.square:
            h, w = x.shape[-2:]
            s = min(H / h, W / w)
            nh, nw = round(h * s), round(w * s)
            x = F.interpolate(x, size=(nh, nw), mode="area")
            out = torch.zeros(x.shape[0], 1, H, W, device=x.device)
            y0, x0 = (H - nh) // 2, (W - nw) // 2
            out[:, :, y0:y0 + nh, x0:x0 + nw] = x
            return out
        return F.interpolate(x, size=(H, W), mode="area")

    @torch.no_grad()
    def forward(self, x, modality):
        H, W = x.shape[-2:]
        z = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        out = {}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            if self.kind == "timm":
                t = self.net.forward_features(z)
                cls, tok = t[:, 0], t[:, self.prefix:]
            elif self.kind == "hf_vit":
                t = self.net(pixel_values=z).last_hidden_state
                cls, tok = t[:, 0], t[:, self.prefix:]
            elif self.kind == "open_clip":
                tr = self.net.visual.trunk
                t = tr.forward_features(z)
                cls, tok = t[:, 0], t[:, tr.num_prefix_tokens:]
                out["joint"] = F.normalize(self.net.encode_image(z).float(), dim=-1)
            elif self.kind == "effnet":
                fm = self.net.extract_features(z)                       # (N, C, H/32, W/32)
                tok = fm.flatten(2).transpose(1, 2)
                cls = tok.amax(1)                                       # max over positions: focal findings
            elif self.kind == "siglip":
                vo = self.net.vision_model(pixel_values=z.half())
                tok, cls = vo.last_hidden_state, vo.pooler_output
                out["joint"] = F.normalize(cls.float(), dim=-1)
        # a CNN with 'same' padding rounds the grid up; a ViT drops the remainder
        gh, gw = (-(-H // self.patch), -(-W // self.patch)) if self.kind == "effnet" else (H // self.patch, W // self.patch)
        grid = tok.float().transpose(1, 2).reshape(len(x), -1, gh, gw)
        out["cls"], out["mean"] = cls.float(), tok.float().mean(1)
        out["grid"] = F.adaptive_avg_pool2d(grid, GRID[modality]).flatten(2).transpose(1, 2)
        return out


def _images(modality, inpaint=None):
    arr = np.load(paths.CACHE / ("mg.npy" if modality == "MG" else "us.npy"), mmap_mode="r")
    if inpaint is not None:
        arr = np.array(arr)
        for i, img in inpaint.items():
            arr[i] = img
    return arr


def extract(key, n_aug=8, batch=16, seed=0, device="cuda", log=print):
    """Encode every image clean, under n_aug augmentations and (US) with overlays inpainted; cache to disk."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES / f"{key}.npz"
    enc = Encoder(key, device)
    manifest, _ = load_tables()
    from .overlay import _inpaint, overlay_masks
    masks, _, _ = overlay_masks(manifest)
    us_raw = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    us_inp = {i: _inpaint(us_raw[i], m) for i, m in masks.items()}
    # every frame without an overlay also gets one pasted from a random donor frame (the donor's own pixels
    # under its mask), as in WI-MIL; frames that have an overlay stay as they are in this source
    rng = np.random.default_rng(seed)
    donors = np.array(sorted(masks))
    paste_from = {i: int(rng.choice(donors)) for i in range(len(us_raw)) if i not in masks}
    us_paste = {}
    for i, d in paste_from.items():
        img = np.array(us_raw[i])
        img[masks[d]] = us_raw[d][masks[d]]
        us_paste[i] = img
    gen = torch.Generator(device=device).manual_seed(seed)
    res = {}
    for m in ("MG", "US"):
        sources = {"clean": _images(m)}
        if m == "US":
            sources["inpainted"] = _images(m, us_inp)
            sources["pasted"] = _images(m, us_paste)
        for src, arr in sources.items():
            views = [0] if src != "clean" else range(n_aug + 1)
            acc = {}
            for v in views:
                for i in range(0, len(arr), batch):
                    x = torch.from_numpy(np.array(arr[i:i + batch])).to(device).float().unsqueeze(1) / 255.0
                    x = enc.prepare(x, m)
                    if v > 0:
                        x = augment(x, m, gen)
                    o = enc(x, m)
                    for k, t in o.items():
                        if k == "grid" and v > 0:
                            continue
                        acc.setdefault((k, v), []).append(t.half().cpu())
            for (k, v), ts in acc.items():
                res.setdefault(f"{m}_{src}_{k}", {})[v] = torch.cat(ts).numpy()
        log(f"[{key}] {m} encoded ({len(sources['clean'])} images, {n_aug} augmented views)")
    flat = {}
    for name, d in res.items():
        flat[name] = np.stack([d[v] for v in sorted(d)]) if len(d) > 1 else d[0]
    flat["US_has_overlay"] = np.array(sorted(masks), dtype=np.int64)
    np.savez(out_path, **flat)
    log(f"[{key}] saved {out_path} ({out_path.stat().st_size / 2 ** 20:.0f} MB)")
    del enc
    torch.cuda.empty_cache()
    return out_path


def load(key):
    with np.load(FEATURES / f"{key}.npz") as z:
        return {k: z[k] for k in z.files}


@torch.no_grad()
def extract_mammoclip_native(batch=2, device="cuda", log=print):
    """Mammo-CLIP on mammograms prepared from the raw films at its own training size (1520x912).

    The cached mammograms are 896x448, smaller than the images Mammo-CLIP was trained on. This variant re-reads the
    originals so that the encoder is compared fairly; its ultrasound features are copied from mammoclip_b2 and are
    only there to keep the file format (the encoder was not trained on ultrasound).
    """
    import zipfile

    from .preprocess import decode, preprocess_mammogram

    ENCODERS["mammoclip_b2"]["hw"] = {"MG": (1520, 912), "US": (480, 640)}
    enc = Encoder("mammoclip_b2", device)
    manifest, _ = load_tables()
    mg = manifest[manifest.modality == "MG"].sort_values("idx")
    cls, mean = [], []
    with zipfile.ZipFile(paths.RAW_ZIP) as z:
        for i in range(0, len(mg), batch):
            ims = [preprocess_mammogram(decode(z.read(m)), out_hw=(1520, 912))[0] for m in mg.member.iloc[i:i + batch]]
            x = torch.from_numpy(np.stack(ims)).to(device).float().unsqueeze(1) / 255.0
            o = enc(x, "MG")
            cls.append(o["cls"].half().cpu().numpy()), mean.append(o["mean"].half().cpu().numpy())
            if i % 200 < batch:
                log(f"[mammoclip_native] {i}/{len(mg)}")
    base = load("mammoclip_b2")
    out = {k: v for k, v in base.items() if not k.startswith("MG_")}
    out["MG_clean_cls"], out["MG_clean_mean"] = np.concatenate(cls)[None], np.concatenate(mean)[None]
    np.savez(FEATURES / "mammoclip_native.npz", **out)
