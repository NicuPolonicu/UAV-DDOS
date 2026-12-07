"""Shared helpers for the Spark stages: config loading, the Spark session, dataset constants."""

import os
import sys
from pathlib import Path

import yaml
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parent.parent

# data/raw/data/<split>/<environment>/<flight>/...
FLIGHT_PATH_RE = r"/data/(train|validation|test)/(neighbourhood|park)/(\d+)/"
KEYS = ["split", "environment", "flight"]

# YOLO class id -> (name, pixel value in the segmentation mask). 0 in the mask is background.
CLASSES = [
    ("ultra_thin", 255),
    ("thin_structures", 240),
    ("small_mesh", 220),
    ("large_mesh", 200),
    ("trees", 180),
    ("buildings", 160),
    ("vehicles", 140),
    ("animals", 100),
    ("other", 80),
]
CLASS_NAMES = [name for name, _ in CLASSES]

IMAGE_WIDTH, IMAGE_HEIGHT = 1280, 720
DEPTH_MAX_M = 100.0      # depth PNGs are uint16, linear 0-100 m
DEPTH_MAX_RAW = 65535    # this raw value means "100 m or further" (sky)


def load_config(path=ROOT / "config.yaml"):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("raw_dir", "lake_dir", "yolo_dir"):
        cfg["dataset"][key] = str(ROOT / cfg["dataset"][key])
    cfg["inference"]["weights"] = str(ROOT / cfg["inference"]["weights"])
    return cfg


def get_spark(app_name):
    # Python workers must use this virtualenv and be able to import the pipeline package.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ["PYTHONPATH"] = f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", 64)  # rows per pandas batch = images per batch
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def with_flight_keys(df, path_col="_metadata.file_path"):
    """Add split / environment / flight columns parsed from each row's source file path."""
    path = F.col(path_col)
    return (
        df.withColumn("split", F.regexp_extract(path, FLIGHT_PATH_RE, 1))
        .withColumn("environment", F.regexp_extract(path, FLIGHT_PATH_RE, 2))
        .withColumn("flight", F.regexp_extract(path, FLIGHT_PATH_RE, 3).cast("int"))
    )
