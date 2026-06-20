"""
VisDrone-DET Fine-Tuning Script
Trains YOLOv8n on the VisDrone-DET dataset for cross-domain surveillance validation.
Ultralytics auto-downloads the dataset on first run.
"""
from ultralytics import YOLO
from datetime import datetime

if __name__ == '__main__':
    print("=" * 60)
    print("  VisDrone-DET Fine-Tuning: YOLOv8n")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Load checkpoint if it exists, otherwise base model
    import os
    last_ckpt = "runs/visdrone/yolov8n_visdrone/weights/last.pt"
    resume_flag = os.path.exists(last_ckpt)
    if resume_flag:
        model = YOLO(last_ckpt)
        print("Resuming from last.pt!")
    else:
        model = YOLO("yolov8n.pt")

    # Fine-tune on VisDrone-DET
    results = model.train(
        data="VisDrone.yaml",
        epochs=50,
        imgsz=640,
        batch=8, # reduced from 16 to prevent CUDA OOM on 4GB VRAM
        name="yolov8n_visdrone",
        project="runs/visdrone",
        exist_ok=True,
        resume=resume_flag,
        verbose=True,
        workers=0, # set to 0 for Windows stability
    )

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Best weights saved to: runs/visdrone/yolov8n_visdrone/weights/best.pt")
    print("=" * 60)
