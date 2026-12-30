"""Paired fused YOLOv8n threshold check. Leave archived results untouched."""
import json
import random
import eval_multi_arch_e2e as e


def main():
    gt, images, categories = e._load_coco_index()
    assert len(images) == 5000
    sample = sorted(random.Random(42).sample(images, 500), key=lambda x: x["id"])
    assert all((e.COCO_VAL_DIR / im["file_name"]).exists() for im in sample)
    assert (e.REPO / "yolov8n.pt").exists()
    modes = []
    for bits in (4, 6):
        for tau in (0, 0.05):
            key = f"{bits}bpc_tau{round(tau*100):03}"
            modes.append(dict(key=key, label=key, bits=bits, tau=tau,
                              per_channel=True, codec="zstd", bitpack=False))
    wire = {}
    e.OUT_DIR = e.REPO / "generated"
    with e.torch.inference_mode():
        result = e.eval_yolo_detector("threshold", "yolov8n.pt", gt, sample,
                                      categories, custom_modes=modes, wire_samples=wire)
    assert all(len(a) == 500 for a in wire.values())
    result["wire_kib"] = wire
    result["image_ids"] = [im["id"] for im in sample]
    for b in (4, 6):
        print(b, "bits, smaller packets", sum(a < z for a, z in
              zip(wire[f"{b}bpc_tau005"], wire[f"{b}bpc_tau000"])))
    (e.OUT_DIR / "threshold_paired.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
