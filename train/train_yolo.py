"""Stage 4: train YOLO with Ultralytics on one GPU. This stage runs outside Spark.

Uses the dataset written by stage 3 (data/yolo/dataset.yaml) and the settings in config.yaml.

Usage:
    python train/train_yolo.py                    # full training
    python train/train_yolo.py --epochs 1 --fraction 0.1   # quick timing run
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import load_config  # noqa: E402


def main():
    cfg = load_config()
    train_cfg = cfg["training"]

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=train_cfg["epochs"])
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the training images to use")
    parser.add_argument("--name", default=train_cfg["run_name"])
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(train_cfg["model"])
    model.train(
        data=f"{cfg['dataset']['yolo_dir']}/dataset.yaml",
        imgsz=train_cfg["imgsz"],
        epochs=args.epochs,
        patience=train_cfg["patience"],
        batch=train_cfg["batch"],
        fraction=args.fraction,
        cache=True,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
