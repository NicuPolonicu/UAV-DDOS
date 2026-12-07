"""Stage 1b: index image / depth / segmentation file paths, one row per frame, joined with the frame's pose.

Only file paths and sizes go into the DataFrame, never pixels.

Output (under dataset.lake_dir):
    frames/   one row per frame, partitioned by split/environment/flight.

Usage:
    python -m pipeline.s1b_index_frames
"""

from pyspark.sql import functions as F

from pipeline.common import KEYS, get_spark, load_config, with_flight_keys

MODALITIES = ["image", "depth", "segmentation"]
POSE_COLUMNS = [
    "timestamp_ns", "event_time",
    "drone_pose_x", "drone_pose_y", "drone_pose_z",
    "drone_orientation_w", "drone_orientation_x", "drone_orientation_y", "drone_orientation_z",
    "linear_velocity_x", "linear_velocity_y", "linear_velocity_z",
]


def main():
    cfg = load_config()["dataset"]
    spark = get_spark("s1b_index_frames")
    lake = cfg["lake_dir"]

    # binaryFile lists the files; the content column is never selected, so no pixels are read.
    files = (
        spark.read.format("binaryFile")
        .load(f"{cfg['raw_dir']}/data/*/*/*/{{{','.join(MODALITIES)}}}/*.png")
        .select(F.regexp_replace("path", "^file:", "").alias("path"), F.col("length").alias("bytes"))
    )
    files = (
        with_flight_keys(files, "path")
        .withColumn("modality", F.regexp_extract("path", r"/(\w+)/\d+\.png$", 1))
        .withColumn("frame", F.regexp_extract("path", r"/(\d+)\.png$", 1).cast("int"))
    )
    frames = (
        files.groupBy(*KEYS, "frame")
        .pivot("modality", MODALITIES)
        .agg(F.first("path").alias("path"), F.first("bytes").alias("bytes"))
    )

    pose = (
        spark.read.parquet(f"{lake}/telemetry")
        .where("img_index >= 0")
        .select(*KEYS, F.col("img_index").alias("frame"), *POSE_COLUMNS)
    )
    frames = frames.join(pose, [*KEYS, "frame"], "left")

    frames.repartition(*KEYS).write.mode("overwrite").partitionBy(*KEYS).parquet(f"{lake}/frames")

    written = spark.read.parquet(f"{lake}/frames")
    written.printSchema()
    (
        written.groupBy("split", "environment")
        .agg(
            F.countDistinct("flight").alias("flights"),
            F.count("*").alias("frames"),
            F.sum(F.col("depth_path").isNull().cast("int")).alias("missing_depth"),
            F.sum(F.col("segmentation_path").isNull().cast("int")).alias("missing_mask"),
            F.sum(F.col("timestamp_ns").isNull().cast("int")).alias("missing_pose"),
            F.round(F.sum(F.col("image_bytes") + F.col("depth_bytes") + F.col("segmentation_bytes")) / 1e9, 2).alias("gb"),
        )
        .orderBy("split", "environment")
        .show()
    )
    spark.stop()


if __name__ == "__main__":
    main()
