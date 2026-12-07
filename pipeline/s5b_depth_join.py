"""Stage 5b: join detections with the depth maps to get a distance per detected obstacle.

The depth map stands in for LiDAR. Detections are grouped per frame so each depth PNG is read once.
Inside a box some pixels belong to the background, so two distances are kept:
    distance_near_m    10th percentile of the depth inside the box (closest part, used for safety)
    distance_median_m  median depth inside the box
Pixels at the maximum raw value (100 m or further, i.e. sky) are ignored; a box with only such
pixels gets null distances.

Output (under dataset.lake_dir):
    obstacles/   detections + distances, partitioned by split/environment/flight.

Usage:
    python -m pipeline.s5b_depth_join
"""

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from pipeline.common import DEPTH_MAX_M, DEPTH_MAX_RAW, KEYS, get_spark, load_config


def add_distances(pdf: pd.DataFrame) -> pd.DataFrame:
    import cv2

    depth = cv2.imread(pdf.depth_path.iloc[0], cv2.IMREAD_UNCHANGED)
    height, width = depth.shape
    near, median = [], []
    for r in pdf.itertuples():
        x1, y1 = max(int(r.x_min), 0), max(int(r.y_min), 0)
        x2, y2 = min(int(np.ceil(r.x_max)), width), min(int(np.ceil(r.y_max)), height)
        crop = depth[y1:y2, x1:x2]
        valid = crop[crop < DEPTH_MAX_RAW]
        if valid.size == 0:
            near.append(None)
            median.append(None)
            continue
        p10, p50 = np.percentile(valid, [10, 50]) / DEPTH_MAX_RAW * DEPTH_MAX_M
        near.append(float(p10))
        median.append(float(p50))
    return pdf.drop(columns="depth_path").assign(distance_near_m=near, distance_median_m=median)


def main():
    lake = load_config()["dataset"]["lake_dir"]
    spark = get_spark("s5b_depth_join")

    detections = spark.read.parquet(f"{lake}/detections")
    depth_paths = spark.read.parquet(f"{lake}/frames").select(*KEYS, "frame", "depth_path")
    joined = detections.join(depth_paths, [*KEYS, "frame"])

    out_schema = detections.schema.simpleString()[len("struct<"):-1].replace(":", " ")
    out_schema += ", distance_near_m double, distance_median_m double"
    obstacles = joined.groupBy(*KEYS, "frame").applyInPandas(add_distances, out_schema)
    obstacles.repartition(*KEYS).write.mode("overwrite").partitionBy(*KEYS).parquet(f"{lake}/obstacles")

    written = spark.read.parquet(f"{lake}/obstacles")
    (
        written.groupBy("class_name")
        .agg(
            F.count("*").alias("detections"),
            F.sum(F.col("distance_near_m").isNull().cast("int")).alias("no_depth"),
            F.round(F.min("distance_near_m"), 1).alias("min_near_m"),
            F.round(F.expr("percentile_approx(distance_near_m, 0.5)"), 1).alias("median_near_m"),
            F.round(F.expr("percentile_approx(distance_median_m, 0.5)"), 1).alias("median_median_m"),
        )
        .orderBy(F.desc("detections"))
        .show()
    )
    spark.stop()


if __name__ == "__main__":
    main()
