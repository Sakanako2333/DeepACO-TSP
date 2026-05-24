import argparse
import csv
import json
import os
import statistics
import subprocess
import sys


VARIANTS = ("base", "island", "confidence", "both")


def parse_args():
    parser = argparse.ArgumentParser(description="Run DeepACO ablation experiments")
    parser.add_argument("--nodes", type=int, nargs="+", default=[50, 100, 500])
    parser.add_argument("--train_nodes", type=int, default=0, help="0 means use the same scale, except TSP500 uses TSP100")
    parser.add_argument("--test_size", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--k_sparse", type=int, default=20)
    parser.add_argument("--n_ants", type=int, default=0)
    parser.add_argument("--use_ls", action="store_true")
    parser.add_argument("--confidence_strength", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def infer_train_nodes(nodes, train_nodes):
    if train_nodes > 0:
        return train_nodes
    return 100 if nodes >= 500 else nodes


def run_one(args, nodes, variant):
    train_nodes = infer_train_nodes(nodes, args.train_nodes)
    cmd = [
        sys.executable,
        "main.py",
        "--nodes",
        str(nodes),
        "--train_nodes",
        str(train_nodes),
        "--test_size",
        str(args.test_size),
        "--batch_size",
        str(args.batch_size),
        "--iterations",
        str(args.iterations),
        "--k_sparse",
        str(args.k_sparse),
        "--n_ants",
        str(args.n_ants),
        "--variant",
        variant,
        "--confidence_strength",
        str(args.confidence_strength),
        "--seed",
        str(args.seed),
    ]
    if args.use_ls:
        cmd.append("--use_ls")

    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    suffix = "LS" if args.use_ls else "NoLS"
    result_path = os.path.join("outputs", f"tsp{nodes}_{variant}_{suffix}", "results.json")
    with open(result_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    config = payload["config"]
    results = payload["results"]
    return {
        "nodes": nodes,
        "train_nodes": train_nodes,
        "variant": variant,
        "use_ls": args.use_ls,
        "test_size": len(results),
        "n_ants": config["n_ants_effective"],
        "iterations": args.iterations,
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
        for variant in VARIANTS:
            rows.append(run_one(args, nodes, variant))

    os.makedirs("outputs", exist_ok=True)
    suffix = "ls" if args.use_ls else "nols"
    out_path = os.path.join("outputs", f"ablation_summary_{suffix}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary written to {out_path}")


if __name__ == "__main__":
    main()
