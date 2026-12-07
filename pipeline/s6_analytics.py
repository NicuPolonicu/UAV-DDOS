"""Stage 6: analytics with Spark SQL over the detected obstacles and their distances.

Each query is printed and saved as a CSV in reports/analytics/; the dashboard reads those files.

Usage:
    python -m pipeline.s6_analytics
"""

from pipeline.common import ROOT, get_spark, load_config

OUT_DIR = ROOT / "reports" / "analytics"

SPEED = "SQRT(POW(linear_velocity_x, 2) + POW(linear_velocity_y, 2) + POW(linear_velocity_z, 2))"


def queries(danger_m):
    return {
        "detections_per_class": f"""
            SELECT class_name, COUNT(*) AS detections, ROUND(AVG(confidence), 3) AS mean_confidence,
                   ROUND(MIN(distance_near_m), 1) AS min_distance_m,
                   ROUND(percentile_approx(distance_near_m, 0.5), 1) AS median_distance_m,
                   SUM(CAST(distance_near_m < {danger_m} AS INT)) AS near_detections
            FROM obstacles GROUP BY class_name ORDER BY detections DESC
        """,
        "distance_bands": """
            SELECT class_name,
                   CASE WHEN distance_near_m < 5 THEN '0-5 m' WHEN distance_near_m < 10 THEN '5-10 m'
                        WHEN distance_near_m < 20 THEN '10-20 m' WHEN distance_near_m < 50 THEN '20-50 m'
                        ELSE '50-100 m' END AS band,
                   COUNT(*) AS detections
            FROM obstacles WHERE distance_near_m IS NOT NULL
            GROUP BY 1, 2 ORDER BY 1, 2
        """,
        # Closest detected obstacle in every frame, with the drone speed and a simple time-to-reach estimate.
        "nearest_per_frame": f"""
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY split, environment, flight, frame ORDER BY distance_near_m) AS rn
                FROM obstacles WHERE distance_near_m IS NOT NULL
            )
            SELECT f.split, f.environment, f.flight, f.frame,
                   r.class_name AS nearest_class, ROUND(r.distance_near_m, 2) AS nearest_distance_m,
                   ROUND({SPEED}, 2) AS speed_ms,
                   ROUND(r.distance_near_m / NULLIF({SPEED}, 0), 2) AS seconds_to_reach
            FROM frames f LEFT JOIN ranked r
              ON f.split = r.split AND f.environment = r.environment AND f.flight = r.flight AND f.frame = r.frame AND r.rn = 1
            ORDER BY f.split, f.environment, f.flight, f.frame
        """,
        "risk_per_flight": f"""
            WITH nearest AS (
                SELECT split, environment, flight, frame, MIN(distance_near_m) AS nearest_m
                FROM obstacles GROUP BY split, environment, flight, frame
            )
            SELECT f.split, f.environment, f.flight, COUNT(*) AS frames,
                   SUM(CAST(n.nearest_m < {danger_m} AS INT)) AS near_frames,
                   ROUND(100 * SUM(CAST(n.nearest_m < {danger_m} AS INT)) / COUNT(*), 1) AS pct_near_frames,
                   ROUND(MIN(n.nearest_m), 1) AS min_distance_m
            FROM frames f LEFT JOIN nearest n
              ON f.split = n.split AND f.environment = n.environment AND f.flight = n.flight AND f.frame = n.frame
            GROUP BY f.split, f.environment, f.flight ORDER BY pct_near_frames DESC
        """,
        "nearest_class_by_environment": f"""
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY split, environment, flight, frame ORDER BY distance_near_m) AS rn
                FROM obstacles WHERE distance_near_m IS NOT NULL
            )
            SELECT environment, class_name AS nearest_class, COUNT(*) AS frames,
                   ROUND(AVG(distance_near_m), 1) AS mean_distance_m
            FROM ranked WHERE rn = 1 GROUP BY environment, class_name ORDER BY environment, frames DESC
        """,
        # Ground-truth boxes against predicted boxes on the validation flights (a count check, not mAP).
        "validation_gt_vs_detected": """
            SELECT COALESCE(g.class_name, d.class_name) AS class_name,
                   COALESCE(g.boxes, 0) AS ground_truth_boxes, COALESCE(d.boxes, 0) AS detected_boxes
            FROM (SELECT class_name, COUNT(*) AS boxes FROM objects WHERE split = 'validation' GROUP BY class_name) g
            FULL OUTER JOIN
                 (SELECT class_name, COUNT(*) AS boxes FROM obstacles WHERE split = 'validation' GROUP BY class_name) d
              ON g.class_name = d.class_name
            ORDER BY ground_truth_boxes DESC
        """,
    }


def main():
    cfg = load_config()
    lake = cfg["dataset"]["lake_dir"]
    spark = get_spark("s6_analytics")
    for table in ("frames", "objects", "obstacles"):
        spark.read.parquet(f"{lake}/{table}").createOrReplaceTempView(table)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, sql in queries(cfg["analytics"]["danger_distance_m"]).items():
        result = spark.sql(sql).toPandas()
        result.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"\n== {name} ({len(result)} rows)\n{result.head(25).to_string(index=False)}")
    spark.stop()


if __name__ == "__main__":
    main()
