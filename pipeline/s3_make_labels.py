"""Stage 3: turn segmentation masks into YOLO bounding-box labels and convert images to JPEG.

For every frame, each class value in the mask is split into connected components and every
component becomes one box. Runs in Spark with mapInPandas, so frames are processed in parallel
and pixels stay inside the Python workers (only the box rows come back to Spark).

Outputs:
    <yolo_dir>/images/<train|val|test>/<environment>_<flight>_<frame>.jpg
    <yolo_dir>/labels/<train|val|test>/<environment>_<flight>_<frame>.txt   (class cx cy w h, normalised)
    <yolo_dir>/dataset.yaml                                                  (Ultralytics dataset file)
    <lake_dir>/objects/    one row per ground-truth box, partitioned by split/environment/flight
    <lake_dir>/frames_yolo/  frame -> JPEG path, used by batch inference

Usage:
    python -m pipeline.s3_make_labels
"""

from pathlib import Path

import pandas as pd
import yaml
from pyspark.sql import functions as F

from pipeline.common import CLASS_NAMES, CLASSES, KEYS, get_spark, load_config

YOLO_SPLIT = {"train": "train", "validation": "val", "test": "test"}

OBJECTS_SCHEMA = (
    "split string, environment string, flight int, frame int, jpeg_path string, "
    "class_id int, class_name string, x_min int, y_min int, width int, height int, area_px int"
)


def make_labeller(yolo_dir, min_area_px, jpeg_quality):
    def label_frames(batches):
        import cv2

        for pdf in batches:
            rows = []
            for r in pdf.itertuples():
                split = YOLO_SPLIT[r.split]
                stem = f"{r.environment}_{r.flight}_{r.frame}"
                jpeg_path = f"{yolo_dir}/images/{split}/{stem}.jpg"

                image = cv2.imread(r.image_path, cv2.IMREAD_COLOR)
                cv2.imwrite(jpeg_path, image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

                mask = cv2.imread(r.segmentation_path, cv2.IMREAD_GRAYSCALE)
                img_h, img_w = mask.shape
                lines = []
                for class_id, (class_name, value) in enumerate(CLASSES):
                    class_mask = (mask == value).astype("uint8")
                    if not class_mask.any():
                        continue
                    count, _, stats, _ = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
                    for x, y, w, h, area in stats[1:count]:  # row 0 is the background component
                        if area < min_area_px:
                            continue
                        lines.append(
                            f"{class_id} {(x + w / 2) / img_w:.6f} {(y + h / 2) / img_h:.6f} "
                            f"{w / img_w:.6f} {h / img_h:.6f}"
                        )
                        rows.append(
                            (r.split, r.environment, r.flight, r.frame, jpeg_path,
                             class_id, class_name, int(x), int(y), int(w), int(h), int(area))
                        )
                # An empty label file marks the frame as a background image for YOLO.
                Path(f"{yolo_dir}/labels/{split}/{stem}.txt").write_text("\n".join(lines))

                # Frames with no boxes still need a row so that frames_yolo covers every frame.
                if not lines:
                    rows.append((r.split, r.environment, r.flight, r.frame, jpeg_path, None, None, None, None, None, None, None))
            yield pd.DataFrame(rows, columns=[f.split()[0] for f in OBJECTS_SCHEMA.split(", ")])

    return label_frames


def main():
    cfg = load_config()
    yolo_dir, lake = cfg["dataset"]["yolo_dir"], cfg["dataset"]["lake_dir"]
    spark = get_spark("s3_make_labels")

    frames = spark.read.parquet(f"{lake}/frames").select(*KEYS, "frame", "image_path", "segmentation_path")
    splits = [YOLO_SPLIT[r.split] for r in frames.select("split").distinct().collect()]
    for split in splits:
        for kind in ("images", "labels"):
            Path(f"{yolo_dir}/{kind}/{split}").mkdir(parents=True, exist_ok=True)

    labeller = make_labeller(yolo_dir, cfg["labels"]["min_area_px"], cfg["labels"]["jpeg_quality"])
    labelled = frames.repartition(spark.sparkContext.defaultParallelism).mapInPandas(labeller, OBJECTS_SCHEMA).cache()

    labelled.select(*KEYS, "frame", "jpeg_path").distinct().repartition(*KEYS) \
        .write.mode("overwrite").partitionBy(*KEYS).parquet(f"{lake}/frames_yolo")
    labelled.where("class_id is not null").drop("jpeg_path").repartition(*KEYS) \
        .write.mode("overwrite").partitionBy(*KEYS).parquet(f"{lake}/objects")

    dataset = {"path": yolo_dir, "names": dict(enumerate(CLASS_NAMES))}
    dataset.update({split: f"images/{split}" for split in splits})
    dataset.setdefault("val", dataset.get("train"))
    Path(f"{yolo_dir}/dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False))

    objects = spark.read.parquet(f"{lake}/objects")
    print("frames:", spark.read.parquet(f"{lake}/frames_yolo").count(), " boxes:", objects.count())
    (
        objects.groupBy("class_id", "class_name")
        .agg(
            F.count("*").alias("boxes"),
            F.countDistinct(*KEYS, "frame").alias("frames"),
            F.expr("percentile_approx(width, 0.5)").alias("median_w"),
            F.expr("percentile_approx(height, 0.5)").alias("median_h"),
        )
        .orderBy("class_id")
        .show()
    )
    spark.stop()


if __name__ == "__main__":
    main()
