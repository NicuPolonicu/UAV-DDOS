"""Stage 1a: parse every flight's metadata.csv and weather.csv into Parquet.

Outputs (under dataset.lake_dir):
    telemetry/  one row per 100 Hz telemetry sample, partitioned by split/environment/flight.
                img_index is the frame number (0-99) for the samples that have an image, -1 otherwise.
    weather/    one row per flight with its weather flags.

Usage:
    python -m pipeline.s1a_parse_csv
"""

from pyspark.sql import functions as F
from pyspark.sql import types as T

from pipeline.common import KEYS, get_spark, load_config, with_flight_keys

TELEMETRY_DOUBLES = [
    "drone_pose_x", "drone_pose_y", "drone_pose_z",
    "drone_orientation_w", "drone_orientation_x", "drone_orientation_y", "drone_orientation_z",
    "camera_pose_x", "camera_pose_y", "camera_pose_z",
    "linear_velocity_x", "linear_velocity_y", "linear_velocity_z",
    "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z",
    "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
    "angular_acceleration_x", "angular_acceleration_y", "angular_acceleration_z",
]
TELEMETRY_SCHEMA = T.StructType(
    [T.StructField("timestamp", T.LongType()), T.StructField("img_index", T.IntegerType())]
    + [T.StructField(name, T.DoubleType()) for name in TELEMETRY_DOUBLES]
)

WEATHER_FLAGS = ["rain", "roadwetness", "snow", "roadsnow", "mapleleaf", "dust", "fog"]
WEATHER_SCHEMA = T.StructType([T.StructField(name, T.DoubleType()) for name in WEATHER_FLAGS])


def main():
    cfg = load_config()["dataset"]
    spark = get_spark("s1a_parse_csv")
    flights_glob = f"{cfg['raw_dir']}/data/*/*/*"

    telemetry = (
        with_flight_keys(
            spark.read.csv(f"{flights_glob}/metadata.csv", header=True, schema=TELEMETRY_SCHEMA, mode="FAILFAST")
        )
        .withColumnRenamed("timestamp", "timestamp_ns")
        .withColumn("event_time", F.timestamp_micros(F.floor(F.col("timestamp_ns") / 1000)))
    )
    (
        telemetry.repartition(*KEYS)
        .write.mode("overwrite")
        .partitionBy(*KEYS)
        .parquet(f"{cfg['lake_dir']}/telemetry")
    )

    weather = with_flight_keys(
        spark.read.csv(f"{flights_glob}/weather.csv", header=True, schema=WEATHER_SCHEMA, mode="FAILFAST")
    ).select(*KEYS, *WEATHER_FLAGS)
    weather.coalesce(1).write.mode("overwrite").parquet(f"{cfg['lake_dir']}/weather")

    # Sanity summary read back from the lake.
    written = spark.read.parquet(f"{cfg['lake_dir']}/telemetry")
    (
        written.groupBy(*KEYS)
        .agg(
            F.count("*").alias("samples"),
            F.sum((F.col("img_index") >= 0).cast("int")).alias("frames"),
            F.min("event_time").alias("start"),
            F.round((F.max("timestamp_ns") - F.min("timestamp_ns")) / 1e9, 1).alias("duration_s"),
        )
        .orderBy(*KEYS)
        .show(50, truncate=False)
    )
    spark.read.parquet(f"{cfg['lake_dir']}/weather").orderBy(*KEYS).show(50)
    spark.stop()


if __name__ == "__main__":
    main()
