"""Train the confidence output of the final ReliabilityFlow model.

In the original training the calibration loss had no gradient path, so the
final confidence layer (update_block.conf_head.conf_head) was never updated
(the checkpoint's optimizer holds no state for it). This script trains ONLY
that layer -- a 3x3 conv on the 128-channel shared confidence features of the
last GRU iteration -- with every other parameter frozen, so flow, log-variance
and failure-mask outputs are bit-identical to the original model.

Target: the confidence is trained to be the probability that the final-flow
end-point error is below 3 px (the same correctness definition used by ECE),
with the binary cross-entropy (a proper scoring rule), on exactly the
evaluation-time output: sigmoid at 1/8 resolution, bilinearly upsampled x8,
20 GRU iterations.

Training data: Sintel training (clean + final) and KITTI-2015 training, i.e.
the data the flow network was already fine-tuned on.

Usage:
  python train_conf_readout.py --cache <results>/conf_readout_cache.pt \
      --out <results>/checkpoint_final_conftrained.pth
"""
from rf_paths import P, DATA_ROOT  # local paths, see README
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils.checkpoint as g
from datasets.flow_datasets import MPISintel, KITTI2015
from utils.flow_utils import normalize_image, pad_to_divisible, unpad

THRESH = 3.0
SINTEL = P(DATA_ROOT, "MPI-Sintel-complete")
KITTI = P(DATA_ROOT, "data_scene_flow")


def extract(model, iters=20):
    """Run the frozen model once per training pair; keep last-iteration shared
    confidence features (fp16, 1/8 res, padded), padding, correctness label
    and validity mask at full resolution."""
    feats = {}
    hook = model.update_block.conf_head.shared.register_forward_hook(
        lambda m, i, o: feats.__setitem__("f", o.detach()))
    sets = [("sintel_clean", MPISintel(SINTEL, "train", "clean")),
            ("sintel_final", MPISintel(SINTEL, "train", "final")),
            ("kitti", KITTI2015(KITTI, "train"))]
    cache = []
    t0 = time.time()
    for name, ds in sets:
        for i in range(len(ds)):
            if ds.flow_list[i] is None:
                continue
            s = ds[i]
            i1, pad = pad_to_divisible(normalize_image(s["img1"][None].to(g.DEVICE)), 8)
            i2, _ = pad_to_divisible(normalize_image(s["img2"][None].to(g.DEVICE)), 8)
            with torch.no_grad():
                out = model.predict(i1, i2, iters=iters)
            flow = unpad(out["flow"], pad)[0]
            gt = s["flow"].to(g.DEVICE)
            valid = s["valid"].to(g.DEVICE).bool() & torch.isfinite(gt).all(0)
            epe = torch.norm(flow - torch.nan_to_num(gt), dim=0)
            cache.append(dict(set=name, feat=feats["f"].half().cpu(), pad=tuple(pad),
                              label=(epe < THRESH).cpu(), valid=valid.cpu(),
                              conf_orig=unpad(out["conf"], pad)[0, 0].half().cpu()))
            if len(cache) % 200 == 0:
                print(f"  extracted {len(cache)} pairs, {(time.time()-t0)/60:.1f} min", flush=True)
    hook.remove()
    return cache


def conf_from_feat(layer, feat, pad):
    p = torch.sigmoid(layer(feat))
    p = F.interpolate(p, scale_factor=8, mode="bilinear", align_corners=False)   # == _upsample_conf
    return unpad(p, list(pad))[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    model = g.load_ours()
    for p in model.parameters():
        p.requires_grad_(False)

    cpath = Path(a.cache)
    if cpath.exists():
        cache = torch.load(cpath, weights_only=False); print("loaded cache", len(cache))
    else:
        cache = extract(model); torch.save(cache, cpath); print("saved cache", len(cache))

    layer = model.update_block.conf_head.conf_head
    w0 = {k: v.clone() for k, v in layer.state_dict().items()}
    for p in layer.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
    n = len(cache); total = a.epochs * n
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))

    # sanity: frozen model output before training == cached original conf
    c = cache[0]
    with torch.no_grad():
        chk = conf_from_feat(layer, c["feat"].float().to(g.DEVICE), c["pad"]).cpu()
    print("reconstruction max |diff| vs model.predict conf:", float((chk - c["conf_orig"].float()).abs().max()))

    log = []
    for ep in range(a.epochs):
        perm = np.random.permutation(n); tot = 0.0
        for k, idx in enumerate(perm):
            c = cache[idx]
            v = c["valid"].to(g.DEVICE)
            p = conf_from_feat(layer, c["feat"].float().to(g.DEVICE), c["pad"]).clamp(1e-6, 1 - 1e-6)
            y = c["label"].to(g.DEVICE).float()
            loss = F.binary_cross_entropy(p[v], y[v])          # mean over the frame's valid pixels
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        log.append(tot / n); print(f"epoch {ep+1}/{a.epochs}  mean BCE {tot/n:.4f}", flush=True)

    # in-sample summary (pixel-pooled) before/after
    with torch.no_grad():                                   # streaming sums (950M pixels do not fit in RAM)
        S = dict(n=0, y=0.0, po=0.0, pn=0.0, bo=0.0, bn=0.0, qo=0.0, qn=0.0)
        for c in cache:
            v = c["valid"].to(g.DEVICE); y = c["label"].to(g.DEVICE)[v].double()
            po = c["conf_orig"].to(g.DEVICE).double()[v]
            pn = conf_from_feat(layer, c["feat"].float().to(g.DEVICE), c["pad"]).double()[v]
            def bsum(p): p = p.clamp(1e-6, 1 - 1e-6); return float(-(y * p.log() + (1 - y) * (1 - p).log()).sum())
            S["n"] += y.numel(); S["y"] += float(y.sum()); S["po"] += float(po.sum()); S["pn"] += float(pn.sum())
            S["bo"] += bsum(po); S["bn"] += bsum(pn)
            S["qo"] += float(((po - y) ** 2).sum()); S["qn"] += float(((pn - y) ** 2).sum())
        N = S["n"]
        summ = dict(n_pixels=int(N), accuracy=S["y"] / N, mean_conf_orig=S["po"] / N, mean_conf_new=S["pn"] / N,
                    bce_orig=S["bo"] / N, bce_new=S["bn"] / N, brier_orig=S["qo"] / N, brier_new=S["qn"] / N)
    print(json.dumps(summ, indent=1))

    ck = torch.load(g.CKPT, map_location="cpu", weights_only=False)
    sd = ck["model"]
    pre = "_orig_mod." if any(k.startswith("_orig_mod.") for k in sd) else ""
    for k, v in layer.state_dict().items():
        key = pre + "update_block.conf_head.conf_head." + k
        assert key in sd; sd[key] = v.detach().cpu()
    out = {"model": sd, "cfg": ck.get("cfg"), "global_step": ck.get("global_step"),
           "note": "checkpoint_final with ONLY update_block.conf_head.conf_head retrained (train_conf_readout.py)",
           "conf_readout_train": dict(epochs=a.epochs, lr=a.lr, data="Sintel train clean+final + KITTI-2015 train",
                                      target="1[EPE<3px]", loss="BCE", per_epoch_bce=log, summary=summ),
           "conf_head_init": {k: v.cpu() for k, v in w0.items()}}
    torch.save(out, a.out); print("saved", a.out)


if __name__ == "__main__":
    main()
