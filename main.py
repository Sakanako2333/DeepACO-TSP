import argparse
import json
import os
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from aco_core import EliteACOCore
from model import DeepACOModel
from utils import generate_pyg_data


def parse_args():
    parser = argparse.ArgumentParser(description="DeepACO TSP evaluation")
    parser.add_argument("--nodes", type=int, default=50)
    parser.add_argument("--train_nodes", type=int, default=50)
    parser.add_argument("--k_sparse", type=int, default=20)
    parser.add_argument("--test_size", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--n_ants", type=int, default=0, help="0 means automatic: 60 for small TSP, 30 for TSP500+")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=0.1)
    parser.add_argument("--elite_ratio", type=float, default=0.1)
    parser.add_argument("--use_ls", action="store_true")
    parser.add_argument(
        "--variant",
        choices=["base", "island", "confidence", "both"],
        default="both",
        help="Ablation switch for the two proposed improvements.",
    )
    parser.add_argument("--confidence_strength", type=float, default=0.75)
    parser.add_argument("--fixed_start", action="store_true")
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def variant_flags(variant):
    return {
        "use_islands": variant in {"island", "both"},
        "use_confidence_scaling": variant in {"confidence", "both"},
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method_suffix = "LS" if args.use_ls else "NoLS"
    out_dir = os.path.join("outputs", f"tsp{args.nodes}_{args.variant}_{method_suffix}")
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(
        "outputs",
        f"tsp{args.train_nodes}_Baseline",
        "checkpoints",
        f"deepaco_tsp{args.train_nodes}.pth",
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}. Run train.py first.")

    model = DeepACOModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    n_ants = args.n_ants if args.n_ants > 0 else (30 if args.nodes >= 500 else 60)
    flags = variant_flags(args.variant)
    aco = EliteACOCore(
        n_ants=n_ants,
        beta=args.beta,
        rho=args.rho,
        use_ls=args.use_ls,
        elite_ratio=args.elite_ratio,
        confidence_strength=args.confidence_strength,
        random_start=not args.fixed_start,
        **flags,
    )

    print(
        f"[Eval] TSP{args.nodes}, checkpoint=TSP{args.train_nodes}, variant={args.variant}, "
        f"ants={n_ants}, iterations={args.iterations}, LS={args.use_ls}, device={device}"
    )

    data_list = generate_pyg_data(args.test_size, args.nodes, args.k_sparse, device)
    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    results = []
    start_time = time.time()

    with torch.no_grad():
        model.eval()
        for batch_idx, batch_data in enumerate(loader):
            eta = model(batch_data)
            batch_size = batch_data.num_graphs
            dist_mat = batch_data.dist_mat.view(batch_size, args.nodes, args.nodes)

            best_len = aco.run(eta, dist_mat, n_iterations=args.iterations)
            results.extend(best_len.detach().cpu().tolist())
            print(f"batch {batch_idx + 1}/{len(loader)} | running mean: {np.mean(results):.4f}")

    elapsed = time.time() - start_time
    mean = float(np.mean(results))
    std = float(np.std(results))
    best = float(np.min(results))
    worst = float(np.max(results))

    config = vars(args).copy()
    config.update(flags)
    config.update({"device": str(device), "n_ants_effective": n_ants, "elapsed_sec": elapsed})

    report = (
        "--- DeepACO TSP Evaluation ---\n"
        f"test_scale: TSP{args.nodes}\n"
        f"checkpoint_scale: TSP{args.train_nodes}\n"
        f"variant: {args.variant}\n"
        f"use_islands: {flags['use_islands']}\n"
        f"use_confidence_scaling: {flags['use_confidence_scaling']}\n"
        f"use_local_search: {args.use_ls}\n"
        f"test_size: {args.test_size}\n"
        f"n_ants: {n_ants}\n"
        f"iterations: {args.iterations}\n"
        f"mean: {mean:.6f}\n"
        f"std: {std:.6f}\n"
        f"best: {best:.6f}\n"
        f"worst: {worst:.6f}\n"
        f"elapsed_sec: {elapsed:.2f}\n"
    )

    print(f"\n{report}")
    with open(os.path.join(out_dir, "final_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
