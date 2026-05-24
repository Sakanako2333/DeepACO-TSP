import argparse
import csv
import json
import os
import statistics


VARIANTS = ("base", "island", "confidence", "both")
SUFFIXES = ("NoLS", "LS")


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize saved DeepACO ablation results")
    parser.add_argument("--nodes", type=int, nargs="+", default=[50, 100, 500])
    return parser.parse_args()


def load_row(nodes, variant, suffix):
    path = os.path.join("outputs", f"tsp{nodes}_{variant}_{suffix}", "results.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    results = payload["results"]
    config = payload["config"]
    return {
        "nodes": nodes,
        "train_nodes": config["train_nodes"],
        "variant": variant,
        "use_ls": suffix == "LS",
        "test_size": len(results),
        "n_ants": config["n_ants_effective"],
        "iterations": config["iterations"],
        "mean": sum(results) / len(results),
        "std": statistics.pstdev(results),
        "best": min(results),
        "worst": max(results),
        "elapsed_sec": config["elapsed_sec"],
    }


def main():
    args = parse_args()
    rows = []
    for nodes in args.nodes:
        for suffix in SUFFIXES:
            for variant in VARIANTS:
                row = load_row(nodes, variant, suffix)
                if row is not None:
                    rows.append(row)

    if not rows:
        raise FileNotFoundError("No result files found under outputs/")

    out_path = os.path.join("outputs", "ablation_summary_combined.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary written to {out_path}")


if __name__ == "__main__":
    main()
