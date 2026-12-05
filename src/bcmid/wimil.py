"""Workflow-invariant multiple-instance learning (WI-MIL).

The audit shows that the examination workflow carries the label into BCMID at three levels: how a study was
filed (both breasts for many negatives, one breast for positives), how much was acquired (positives have more
ultrasound frames) and what the operator marked (colour Doppler and coloured calipers are more frequent in
positive studies). A model trained on intact studies can learn these routes. WI-MIL removes them from training
with three ingredients:

1. Workflow-counterfactual views. Each training study is shown as a random counterfactual of its own workflow:
   a study with both breasts is reduced to one breast with probability P_FILING; the ultrasound bag size is drawn
   uniformly between one frame and the cap, so that the number of frames carries no information; coloured
   overlays are inpainted with probability P_REMOVE on frames that have them, and an overlay taken from another
   frame is pasted with probability P_PASTE on frames that do not. Pasting matters: removal alone would only
   weaken the association, while pasting overlays onto frames of every class breaks it.
2. Counterfactual invariance of the representation. Two independent counterfactual views of every study are
   encoded, and the cosine distance between their study embeddings is penalised, so the representation, not
   only the output, must ignore the workflow.
3. Metadata-balanced weights. The classification loss is weighted so that, in the weighted training set, the
   label is independent of the five pixel-free metadata descriptors (train.metadata_weights).

Probabilities and the loss weight were fixed before training and were not tuned.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import paths
from .data import MODALITIES

P_FILING = 0.5
P_REMOVE = 0.5
P_PASTE = 0.25
LAMBDA_INV = 1.0
LAT_CODE = {"L": 0, "R": 1}


class WorkflowAugmenter:
    """Holds per-image laterality and the overlay masks / inpainted frames at training resolution, on the device."""

    def __init__(self, ds, log=print):
        from .overlay import _inpaint, overlay_masks

        self.ds, dev = ds, ds.device
        man = ds.manifest
        mg = man[man.modality == "MG"]
        lat = dict(zip(mg.idx.astype(int), mg.laterality.map(LAT_CODE).fillna(2).astype(int)))
        self.mg_lat = {pid: torch.as_tensor([lat[int(i)] for i in ii.cpu().numpy()], device=dev)
                       for pid, ii in ds.index["MG"].items()}
        log("WI-MIL: finding coloured overlays ...")
        masks, _, _ = overlay_masks(man)
        us_cache = np.load(paths.CACHE / "us.npy", mmap_mode="r")
        hw = tuple(ds.hw["US"])
        self.has_overlay = torch.zeros(len(ds.images["US"]), dtype=torch.bool, device=dev)
        keys = sorted(masks)
        h, w = hw
        clean, mk = [], []
        for i in keys:              # inpaint at cache resolution, then reduce to training resolution right away
            img = _inpaint(np.asarray(us_cache[i]), masks[i])
            clean.append(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))
            mk.append(cv2.resize(masks[i].astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 0)
        self.clean = torch.from_numpy(np.stack(clean)).to(dev)
        self.mask = torch.from_numpy(np.stack(mk)).to(dev)
        self.slot = torch.full((len(ds.images["US"]),), -1, dtype=torch.long, device=dev)
        self.slot[torch.as_tensor(keys, device=dev)] = torch.arange(len(keys), device=dev)
        self.has_overlay[torch.as_tensor(keys, device=dev)] = True
        self.slot_to_global = torch.as_tensor(keys, device=dev)
        log(f"WI-MIL: {len(keys)} ultrasound frames with overlays prepared")

    def batch(self, pids, k_max, gen):
        """One workflow-counterfactual view of each study: (images, bags) like BCMID.batch."""
        ds, dev = self.ds, self.ds.device
        images, bags = {}, {}
        for m in MODALITIES:
            idx, bag = [], []
            for b, pid in enumerate(pids):
                ii = ds.index[m][pid]
                if m == "MG":
                    lat = self.mg_lat[pid]
                    if (lat == 0).any() and (lat == 1).any() and torch.rand(1, generator=gen).item() < P_FILING:
                        side = int(torch.randint(2, (1,), generator=gen).item())
                        ii = ii[lat == side]
                    if len(ii) > k_max[m]:
                        ii = ii[torch.randperm(len(ii), generator=gen)[:k_max[m]].to(dev)]
                else:
                    k = int(torch.randint(1, min(len(ii), k_max[m]) + 1, (1,), generator=gen).item())
                    ii = ii[torch.randperm(len(ii), generator=gen)[:k].to(dev)]
                idx.append(ii)
                bag.append(torch.full((len(ii),), b, device=dev, dtype=torch.long))
            idx = torch.cat(idx)
            x = ds.images[m][idx].clone()
            if m == "US":
                x = self._overlays(idx, x, gen)
            images[m] = x.unsqueeze(1).float() / 255.0
            bags[m] = torch.cat(bag)
        return images, bags

    def _overlays(self, idx, x, gen):
        n = len(idx)
        u = torch.rand(n, generator=gen).to(x.device)
        has = self.has_overlay[idx]
        remove = has & (u < P_REMOVE)
        if remove.any():
            x[remove] = self.clean[self.slot[idx[remove]]]
        paste = ~has & (u < P_PASTE)
        if paste.any():
            donors = torch.randint(len(self.clean), (int(paste.sum()),), generator=gen).to(x.device)
            donor_global = self.slot_to_global[donors]      # the donor frame's own pixels under its overlay mask
            dm = self.mask[donors]
            xs = x[paste]
            xs[dm] = self.ds.images["US"][donor_global][dm]
            x[paste] = xs
        return x


def invariance_loss(emb_a, emb_b):
    """Mean cosine distance between the study embeddings of two counterfactual views."""
    return (1 - F.cosine_similarity(emb_a.float(), emb_b.float(), dim=1)).mean()
