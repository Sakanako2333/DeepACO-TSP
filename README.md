# GNN-Enhanced Ant Colony Optimization for TSP

This repository contains the implementation and experimental artifacts for the undergraduate thesis:

**基于图神经网络增强蚁群算法的旅行商问题求解与实现**

The project studies how to solve Euclidean Traveling Salesman Problem (TSP) instances with a Graph Neural Network (GNN) enhanced Ant Colony Optimization (ACO) framework. The GNN predicts edge-level heuristic priors, ACO performs iterative tour construction with pheromone feedback, and 2-opt local search refines elite tours.

## Main Contributions

- Implements a DeepACO-style sparse GNN + ACO solver for TSP.
- Adds a tensor-broadcast heterogeneous island model, where ants are divided into pheromone-dominant, GNN-prior-dominant, and balanced roles.
- Explores GNN confidence-based dynamic heuristic scaling using normalized entropy of candidate edge distributions.
- Provides ablation results on TSP50, TSP100, and TSP500, including saved result files, trained checkpoints, figures, thesis PDF, and defense slides.

## Repository Structure

```text
.
├── aco_core.py                 # ACO search core, island model, confidence scaling, 2-opt
├── model.py                    # Sparse GNN model for edge heuristic prediction
├── utils.py                    # TSP instance generation and PyG graph construction
├── train.py                    # GNN training script
├── main.py                     # Single evaluation entry point
├── run_ablation.py             # Batch ablation runner
├── summarize_results.py        # Result summarization script
├── outputs/                    # Checkpoints and experimental result files
├── figures/                    # Figures used in the thesis and defense
└── docs/                       # Thesis PDF, defense slides, and defense script
```

## Environment

The experiments were developed and tested on:

- Windows 11
- Python 3.13
- NVIDIA GPU with CUDA support
- PyTorch
- PyTorch Geometric
- NumPy
- Numba

Install dependencies with:

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation may depend on the local CUDA version. If the command above cannot install a compatible GPU build, please follow the official PyTorch and PyG installation instructions for your CUDA environment.

## Usage

Train a baseline GNN checkpoint:

```bash
python train.py --nodes 50 --epochs 50 --steps_per_epoch 128 --batch_size 16
python train.py --nodes 100 --epochs 50 --steps_per_epoch 128 --batch_size 16
```

Run one evaluation:

```bash
python main.py --nodes 50 --train_nodes 50 --variant island --test_size 30 --iterations 20 --use_ls
```

Run the four-strategy ablation:

```bash
python run_ablation.py --nodes 50 100 500 --test_size 30 --iterations 20 --use_ls
python summarize_results.py
```

The `variant` argument supports:

- `base`: homogeneous ant population
- `island`: heterogeneous island ant roles
- `confidence`: GNN entropy-based dynamic scaling
- `both`: island model plus confidence scaling

For TSP500, this project uses the TSP100 checkpoint for cross-scale inference:

```bash
python main.py --nodes 500 --train_nodes 100 --variant island --test_size 30 --iterations 20 --use_ls
```

## Key Experimental Results

Random-start ACO with 2-opt local search:

| Scale | Base Mean | Island Mean | Relative Improvement |
|---|---:|---:|---:|
| TSP50 | 5.7955 | 5.7791 | 0.28% |
| TSP100 | 8.0005 | 7.9881 | 0.16% |
| TSP500 | 18.1248 | 18.0823 | 0.23% |

Four-strategy ablation with 2-opt local search:

| Scale | Base | Island | Confidence | Both |
|---|---:|---:|---:|---:|
| TSP50 | 6.0455 | **6.0028** | 6.0802 | 6.0482 |
| TSP100 | 8.2531 | **8.2067** | 8.2701 | 8.2628 |
| TSP500 | 18.2693 | **18.1670** | 18.3051 | 18.2624 |

The heterogeneous island model gives small but consistent improvements without changing the GNN architecture or adding trainable parameters. The confidence-scaling strategy is implemented and evaluated, but the current entropy-only form does not provide stable improvement, suggesting that neural confidence should be modeled together with the dynamic ACO search state.

## Included Artifacts

- `outputs/`: JSON, TXT, CSV summaries and trained checkpoints.
- `figures/`: result charts and architecture figure.
- `docs/thesis.pdf`: final thesis PDF.
- `docs/defense_slides.pptx`: defense PowerPoint.
- `docs/defense_script_and_qa.md`: defense script and Q&A preparation notes.

## Notes

This repository is intended for academic reproduction and thesis defense review. The implementation focuses on controlled ablation within the same codebase rather than absolute performance comparison across different training budgets or solver configurations.

