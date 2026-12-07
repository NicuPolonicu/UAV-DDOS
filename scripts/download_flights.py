"""Download the flights selected in config.yaml from the DDOS dataset on Hugging Face.

Usage:
    python scripts/download_flights.py --dry-run   # show what would be fetched
    python scripts/download_flights.py             # download (resumable, skips existing files)
"""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Flights available on the Hub per split and environment.
AVAILABLE = {
    "train": {"neighbourhood": 250, "park": 50},
    "validation": {"neighbourhood": 15, "park": 5},
    "test": {"neighbourhood": 15, "park": 5},
}
GB_PER_FLIGHT = {"image": 0.160, "depth": 0.060, "segmentation": 0.004}  # measured on train/neighbourhood/0


def selected_flights(max_flights):
    """Yield (split, env, flight_number) for every flight the config asks for."""
    for split, envs in AVAILABLE.items():
        for env, available in envs.items():
            wanted = (max_flights.get(split) or {}).get(env, 0)
            count = available if wanted is None else min(wanted, available)
            for flight in range(count):
                yield split, env, flight


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=ROOT / "config.yaml", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="list flights and size, download nothing")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())["dataset"]
    flights = list(selected_flights(cfg["max_flights"]))
    modalities = cfg["modalities"]

    patterns = []
    for split, env, flight in flights:
        base = f"data/{split}/{env}/{flight}"
        patterns.append(f"{base}/*.csv")
        patterns += [f"{base}/{modality}/*" for modality in modalities]

    size_gb = len(flights) * sum(GB_PER_FLIGHT.get(m, 0.17) for m in modalities)
    raw_dir = ROOT / cfg["raw_dir"]
    print(f"{len(flights)} flights, modalities {modalities}, roughly {size_gb:.1f} GB -> {raw_dir}")
    for split, env, flight in flights:
        print(f"  {split}/{env}/{flight}")

    if args.dry_run or not flights:
        return

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=cfg["repo_id"],
        repo_type="dataset",
        local_dir=raw_dir,
        allow_patterns=patterns,
    )
    print("Done.")


if __name__ == "__main__":
    main()
