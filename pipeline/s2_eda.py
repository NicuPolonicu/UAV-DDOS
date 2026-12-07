"""Stage 2: exploratory analysis with Spark SQL over the Parquet lake.

Needs the tables from stages 1a, 1b and 3 (the class statistics come from the ground-truth boxes).
Each query is printed and saved as a CSV in reports/eda/.

Usage:
    python -m pipeline.s2_eda
"""

from pipeline.common import IMAGE_HEIGHT, IMAGE_WIDTH, ROOT, get_spark, load_config

OUT_DIR = ROOT / "reports" / "eda"
FRAME_PX = IMAGE_WIDTH * IMAGE_HEIGHT

QUERIES = {
    "frames_per_split": """
        SELECT split, environment, COUNT(DISTINCT flight) AS flights, COUNT(*) AS frames
        FROM frames GROUP BY split, environment ORDER BY split, environment
    """,
    # How often each class appears and how much of the image it covers.
    "class_distribution": f"""
        SELECT class_id, class_name,
               COUNT(*) AS boxes,
               COUNT(DISTINCT split, environment, flight, frame) AS frames_with_class,
               ROUND(100 * COUNT(DISTINCT split, environment, flight, frame) / (SELECT COUNT(*) FROM frames), 1) AS pct_frames,
               ROUND(100 * SUM(area_px) / ((SELECT COUNT(*) FROM frames) * {FRAME_PX}), 3) AS pct_pixels,
               percentile_approx(width * height, 0.5) AS median_box_px
        FROM objects GROUP BY class_id, class_name ORDER BY class_id
    """,
    "class_by_environment": """
        SELECT environment, class_name, COUNT(*) AS boxes,
               COUNT(DISTINCT split, flight, frame) AS frames_with_class
        FROM objects GROUP BY environment, class_name ORDER BY environment, boxes DESC
    """,
    # Thin structures (wires, poles, meshes) are the hard and dangerous obstacles for a drone.
    "thin_structure_frequency": """
        WITH thin AS (
            SELECT DISTINCT split, environment, flight, frame FROM objects
            WHERE class_name IN ('ultra_thin', 'thin_structures', 'small_mesh', 'large_mesh')
        )
        SELECT f.environment, COUNT(*) AS frames, COUNT(t.frame) AS frames_with_thin,
               ROUND(100 * COUNT(t.frame) / COUNT(*), 1) AS pct_frames_with_thin
        FROM frames f LEFT JOIN thin t
          ON f.split = t.split AND f.environment = t.environment AND f.flight = t.flight AND f.frame = t.frame
        GROUP BY f.environment ORDER BY f.environment
    """,
    "boxes_per_frame": """
        WITH per_frame AS (
            SELECT f.environment, COUNT(o.class_id) AS boxes
            FROM frames f LEFT JOIN objects o
              ON f.split = o.split AND f.environment = o.environment AND f.flight = o.flight AND f.frame = o.frame
            GROUP BY f.split, f.environment, f.flight, f.frame
        )
        SELECT environment, ROUND(AVG(boxes), 1) AS mean_boxes, percentile_approx(boxes, 0.5) AS median_boxes,
               MAX(boxes) AS max_boxes, SUM(CAST(boxes = 0 AS INT)) AS empty_frames
        FROM per_frame GROUP BY environment ORDER BY environment
    """,
    "weather": """
        SELECT COUNT(*) AS flights,
               SUM(CAST(rain > 0 AS INT)) AS rain, SUM(CAST(snow > 0 AS INT)) AS snow, SUM(CAST(fog > 0 AS INT)) AS fog,
               SUM(CAST(dust > 0 AS INT)) AS dust, SUM(CAST(mapleleaf > 0 AS INT)) AS mapleleaf,
               SUM(CAST(roadwetness > 0 AS INT)) AS roadwetness, SUM(CAST(roadsnow > 0 AS INT)) AS roadsnow
        FROM weather
    """,
    # drone_pose_z is negative above ground (NED frame), so altitude = -z.
    "pose_per_flight": """
        SELECT split, environment, flight,
               ROUND(AVG(-drone_pose_z), 1) AS mean_altitude_m,
               ROUND(MIN(-drone_pose_z), 1) AS min_altitude_m,
               ROUND(MAX(-drone_pose_z), 1) AS max_altitude_m,
               ROUND(AVG(SQRT(POW(linear_velocity_x, 2) + POW(linear_velocity_y, 2) + POW(linear_velocity_z, 2))), 1) AS mean_speed_ms,
               ROUND(MAX(SQRT(POW(linear_velocity_x, 2) + POW(linear_velocity_y, 2) + POW(linear_velocity_z, 2))), 1) AS max_speed_ms,
               ROUND(MAX(SQRT(POW(linear_acceleration_x, 2) + POW(linear_acceleration_y, 2) + POW(linear_acceleration_z, 2))), 1) AS max_accel_ms2
        FROM telemetry GROUP BY split, environment, flight ORDER BY split, environment, flight
    """,
}


def main():
    lake = load_config()["dataset"]["lake_dir"]
    spark = get_spark("s2_eda")
    for table in ("telemetry", "weather", "frames", "objects"):
        spark.read.parquet(f"{lake}/{table}").createOrReplaceTempView(table)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, sql in QUERIES.items():
        result = spark.sql(sql).toPandas()
        result.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"\n== {name}\n{result.to_string(index=False)}")
    spark.stop()


if __name__ == "__main__":
    main()
