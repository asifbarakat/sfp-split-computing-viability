#!/usr/bin/env python3
"""Cross-family operator-transfer probe: apply the zero-parameter SFP operator (native-scale sparsity
threshold + per-tensor INT8 quantization) to a NON-YOLO detector's transmitted backbone features
(the stride-8/16/32 levels that cross the split) and measure behavioral fidelity against the
uncompressed detector. Tests whether the operator generalizes off the YOLO family -- here RetinaNet
with a ResNet-50 backbone, whose ReLU activations have a different magnitude distribution than
YOLOv8n's SiLU features -- without any retuning. Behavioral fidelity is self-referential (full vs
compressed detections of the SAME model), so it needs no ground-truth labels.

Canonical Behavioral Fidelity convention (matches validate_coco_val2017.py / eval_yolo11n_pipeline.py):
0.4*count_ratio + 0.4*class-consistent match rate (recall) + 0.2*confidence preservation (kappa=10).

Usage:  python eval_crossfamily_pipeline.py            # RetinaNet-R50-FPN on the VisDrone images
        python eval_crossfamily_pipeline.py --model fcos_resnet50_fpn
Output: pi5_results/eval_crossfamily_<model>.json
"""
from __future__ import annotations
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np
import torch
import torchvision.models.detection as det
from torchvision.io import read_image, ImageReadMode

REPO = Path(__file__).resolve().parent


def sfp_compress(t, tau):
    """Native-scale magnitude threshold, then per-tensor min-max INT8 quant with zero preservation."""
    mask = t.abs() >= tau
    ts = t * mask
    lo, hi = ts.min(), ts.max()
    if hi > lo:
        scale = (hi - lo) / 255.0
        q = torch.clamp(((ts - lo) / scale).round(), 0, 255)
        ts = lo + q * scale
    zeroed = (~mask).float().mean().item()
    return ts * mask, zeroed


def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0


def fidelity(base, comp):
    """base/comp: lists of (box, cls, conf). Canonical recall + conf*10 (see module docstring)."""
    nb, nc = len(base), len(comp)
    count_ratio = min(nc, nb) / nb if nb else 1.0
    used, m, dcf = set(), 0, []
    for bx, bc, bf in base:
        bi, bj = 0.0, -1
        for j, (cx, cc, cf) in enumerate(comp):
            if j in used or bc != cc:
                continue
            v = iou(bx, cx)
            if v > bi:
                bi, bj = v, j
        if bi >= 0.5 and bj >= 0:
            used.add(bj); m += 1; dcf.append(abs(bf - comp[bj][2]))
    recall = m / nb if nb else 1.0
    conf_score = max(0.0, 1 - (np.mean(dcf) if dcf else 0.0) * 10)
    return (0.4 * count_ratio + 0.4 * recall + 0.2 * conf_score) * 100


def detect(model, img, conf):
    with torch.no_grad():
        o = model([img])[0]
    keep = o["scores"] >= conf
    b = o["boxes"][keep].cpu().numpy(); c = o["labels"][keep].cpu().numpy(); s = o["scores"][keep].cpu().numpy()
    return [(b[i], int(c[i]), float(s[i])) for i in range(len(s))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="retinanet_resnet50_fpn")
    ap.add_argument("--img-dir", default="visdrone_images")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=548)
    ap.add_argument("--map", action="store_true",
                    help="also compute agreement-mAP (COCO protocol, baseline dets as GT)")
    ap.add_argument("--coco-gt", default=None,
                    help="path to instances_val2017.json for REAL ground-truth mAP "
                         "(use with --img-dir <coco/val2017> and --conf 0.001)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = getattr(det, args.model)(weights="DEFAULT").eval().to(dev)

    # Hook the backbone body: when armed, replace each transmitted feature level with its
    # SFP-compressed version (these are the stride-8/16/32 tensors that cross the split).
    state = {"on": False, "spars": [], "payload": 0}
    def hook(mod, inp, out):
        if not state["on"]:
            return None
        new = type(out)()
        payload = 0
        for k, v in out.items():
            cv, z = sfp_compress(v, args.tau)
            state["spars"].append(z)
            payload += v.shape[1] * v.shape[2] * v.shape[3]  # C*H*W bytes (INT8)
            new[k] = cv
        state["payload"] = payload
        return new
    h = model.backbone.body.register_forward_hook(hook)

    imgs = sorted(glob.glob(os.path.join(args.img_dir, "**", "*.jpg"), recursive=True)) \
        or sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    imgs = imgs[:args.limit]
    fids, n_base, t0 = [], 0, time.time()
    gt_imgs, gt_anns, dt_dets, ann_id = [], [], [], 1
    gt_real, fname2id, dt_base, dt_comp, eval_ids = None, {}, [], [], []
    if args.coco_gt:
        from pycocotools.coco import COCO
        gt_real = COCO(args.coco_gt)
        fname2id = {im["file_name"]: i for i, im in gt_real.imgs.items()}
    for p in imgs:
        try:
            img = (read_image(p, ImageReadMode.RGB).float() / 255.0).to(dev)
        except Exception:
            continue
        state["on"] = False
        base = detect(model, img, args.conf)
        if not base and not args.coco_gt:
            continue
        state["on"] = True
        comp = detect(model, img, args.conf)
        if base:
            fids.append(fidelity(base, comp))
            n_base += len(base)
            if args.map:
                iid = len(gt_imgs); gt_imgs.append({"id": iid})
                for bx, bc, bf in base:  # baseline detections become ground truth
                    w, hh = float(bx[2]-bx[0]), float(bx[3]-bx[1])
                    gt_anns.append({"id": ann_id, "image_id": iid, "category_id": int(bc),
                                    "bbox": [float(bx[0]), float(bx[1]), w, hh], "area": w*hh, "iscrowd": 0})
                    ann_id += 1
                for cx, cc, cf in comp:  # compressed-pipeline detections are the predictions
                    w, hh = float(cx[2]-cx[0]), float(cx[3]-cx[1])
                    dt_dets.append({"image_id": iid, "category_id": int(cc),
                                    "bbox": [float(cx[0]), float(cx[1]), w, hh], "score": float(cf)})
        if args.coco_gt:
            cid = fname2id.get(os.path.basename(p))
            if cid is not None:
                eval_ids.append(cid)
                for bx, bc, bf in base:   # baseline predictions vs real COCO GT
                    w, hh = float(bx[2]-bx[0]), float(bx[3]-bx[1])
                    dt_base.append({"image_id": cid, "category_id": int(bc),
                                    "bbox": [float(bx[0]), float(bx[1]), w, hh], "score": float(bf)})
                for cx, cc, cf in comp:   # SFP-compressed predictions vs real COCO GT
                    w, hh = float(cx[2]-cx[0]), float(cx[3]-cx[1])
                    dt_comp.append({"image_id": cid, "category_id": int(cc),
                                    "bbox": [float(cx[0]), float(cx[1]), w, hh], "score": float(cf)})

    h.remove()
    arr = np.array(fids)
    ci = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    res = {
        "model": args.model, "n_images_with_dets": len(arr), "total_baseline_dets": n_base,
        "tau": args.tau, "conf": args.conf,
        "mean_fidelity_pct": round(float(arr.mean()), 2),
        "fidelity_ci95": round(float(ci), 2),
        "fidelity_std": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "high_ge90_frac": round(float((arr >= 90).mean()), 3),
        "avg_sparsity_pct": round(float(np.mean(state["spars"]) * 100), 2) if state["spars"] else 0.0,
        "payload_kb_int8": round(state["payload"] / 1024, 1),
        "seconds": round(time.time() - t0, 1),
    }
    if args.map and gt_anns:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        cats = sorted({a["category_id"] for a in gt_anns})
        gt = COCO()
        gt.dataset = {"images": gt_imgs, "annotations": gt_anns, "categories": [{"id": c} for c in cats]}
        gt.createIndex()
        dt = gt.loadRes(dt_dets) if dt_dets else gt
        E = COCOeval(gt, dt, "bbox"); E.evaluate(); E.accumulate(); E.summarize()
        res["agreement_map5095"] = round(float(E.stats[0]), 4)
        res["agreement_map50"] = round(float(E.stats[1]), 4)
        res["map_note"] = "COCO mAP protocol with the uncompressed detector's outputs as ground truth"
    if args.coco_gt and eval_ids:
        from pycocotools.cocoeval import COCOeval
        ids = sorted(set(eval_ids))
        def real_map(dt):
            if not dt:
                return [0.0, 0.0]
            E = COCOeval(gt_real, gt_real.loadRes(dt), "bbox")
            E.params.imgIds = ids
            E.evaluate(); E.accumulate(); E.summarize()
            return [round(float(E.stats[1]), 4), round(float(E.stats[0]), 4)]
        b, c = real_map(dt_base), real_map(dt_comp)
        res["real_gt_n_images"] = len(ids)
        res["real_gt_baseline_map50"], res["real_gt_baseline_map5095"] = b
        res["real_gt_compressed_map50"], res["real_gt_compressed_map5095"] = c
        res["real_gt_map50_delta"] = round(b[0] - c[0], 4)
        res["real_gt_map5095_delta"] = round(b[1] - c[1], 4)
        res["real_gt_note"] = ("COCO val2017 ground truth; baseline vs SFP-compressed " + args.model
                               + " mAP -- operator accuracy cost = delta")
    (REPO / "pi5_results").mkdir(exist_ok=True)
    tag = "_cocogt" if args.coco_gt else ""   # keep COCO real-GT runs separate from VisDrone agreement-mAP
    out = REPO / "pi5_results" / f"eval_crossfamily_{args.model}{tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
