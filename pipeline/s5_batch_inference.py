"""Stage 5: batch inference with the trained YOLO model, run inside Spark with mapInPandas.

The frame list is squeezed into inference.partitions partitions (one GPU), the model is loaded
once per partition and images are sent to the GPU in batches.

Output (under dataset.lake_dir):
    detections/   one row per predicted box, partitioned by split/environment/flight.

Usage:
    python -m pipeline.s5_batch_inference
"""

import pandas as pd
from pyspark.sql import functions as F

from pipeline.common import KEYS, get_spark, load_config

DETECTIONS_SCHEMA = (
    "split string, environment string, flight int, frame int, class_id int, class_name string, "
    "confidence float, x_min float, y_min float, x_max float, y_max float"
)
COLUMNS = [f.split()[0] for f in DETECTIONS_SCHEMA.split(", ")]


def make_predictor(weights, conf, imgsz, batch):
    def predict(batches):
        from ultralytics import YOLO

        model = YOLO(weights)  # once per partition
        for pdf in batches:
            rows = []
            for start in range(0, len(pdf), batch):
                chunk = pdf.iloc[start:start + batch]
                results = model.predict(list(chunk.jpeg_path), conf=conf, imgsz=imgsz, verbose=False)
                for r, result in zip(chunk.itertuples(), results):
                    boxes = result.boxes
                    for cls, score, (x1, y1, x2, y2) in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                        rows.append(
                            (r.split, r.environment, r.flight, r.frame, int(cls), result.names[int(cls)], score, x1, y1, x2, y2)
                        )
            yield pd.DataFrame(rows, columns=COLUMNS)

    return predict


def main():
    cfg = load_config()
    lake, inf = cfg["dataset"]["lake_dir"], cfg["inference"]
    spark = get_spark("s5_batch_inference")

    frames = spark.read.parquet(f"{lake}/frames_yolo").select(*KEYS, "frame", "jpeg_path")
    predictor = make_predictor(inf["weights"], inf["conf"], cfg["training"]["imgsz"], inf["batch"])
    detections = frames.coalesce(inf["partitions"]).mapInPandas(predictor, DETECTIONS_SCHEMA)
    detections.write.mode("overwrite").partitionBy(*KEYS).parquet(f"{lake}/detections")

    written = spark.read.parquet(f"{lake}/detections")
    print("frames:", frames.count(), " detections:", written.count())
    (
        written.groupBy("class_id", "class_name")
        .agg(F.count("*").alias("detections"), F.round(F.avg("confidence"), 3).alias("mean_conf"))
        .orderBy("class_id")
        .show()
    )
    spark.stop()


if __name__ == "__main__":
    main()
