# CMA-NAS: Cooperative Metaheuristic Neural Architecture Search

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900?logo=nvidia&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

**CMA-NAS** is a modular, problem-agnostic **Cooperative Metaheuristic Algorithm (CMA)** framework applied to **Neural Architecture Search (NAS)**. It combines role-based evolutionary search, Ant Colony Optimization (ACO) pheromone synchronization, zero-cost proxies (SynFlow), and multi-stream parallel GPU evaluation to discover high-performing Convolutional Neural Networks (CNNs) under explicit parameter budgets.

---

## Key Highlights

### 1. Problem-Agnostic Optimization Engine (`cma_core/`)
* **Abstract Interface (`OptimizationProblem`):** Decouples the metaheuristic engine from the target domain, allowing `UniversalCMA` to solve both discrete combinatorial problems (e.g., TSP) and deep learning architecture search without modifying the core solver.
* **Role-Based Population Dynamics:** Partitions the population into three specialized groups:
  * **Maintainers (20%):** Exploit elite solutions via crossover, low-severity mutation, and local search.
  * **Restorers (55%):** Balance exploration and exploitation within mid-tier candidates.
  * **Explorers (25%):** Inject structural diversity via high-severity mutations and fresh candidates.
* **Three-Phase Search Loop:** Alternates between **Search** (worst-replacement within role groups), **Escape** (age-based elimination to prevent stagnation), and **Synchronize** (ACO-inspired global pheromone updates and solution construction), backed by a smart chaos restart mechanism.

### 2. Hybrid-Proxy Neural Architecture Search (`nas/NAS.py`, `nas/builder.py`)
* **Expressive DAG Search Space:** Represents architectures as variable-depth `(operator_id, source_layer_idx)` matrices with 8 operators: `3x3 Conv`, `1x1 Conv`, `Depthwise Separable Conv`, `MBConv 5x5` (with Squeeze-and-Excitation & DropPath), `Dilated Conv 3x3`, `MaxPool`, `AvgPool`, and `Skip Connect`.
* **Automatic Shape & Channel Alignment (`AutoAdapter`):** Dynamically resolves spatial and channel mismatches across arbitrary skip connections via $1\times 1$ projections and nearest-neighbor interpolation, paired with linear stochastic depth (`DropPath`).
* **Multi-Objective Hybrid Cost Function:**
  * **Zero-Cost Structural & Gradient Proxy:** Combines rule-based topological heuristics (pooling schedule, dead-end detection, resolution targeting) with logarithmic **SynFlow** scores and an adaptive parameter-budget penalty.
  * **Real Training & Loss-Slope Bonus:** Promotes top candidates to short-horizon GPU training and rewards architectures exhibiting steep, sustained late-epoch loss reduction (`tanh`-scaled linear regression slope).

### 3. High-Throughput GPU Evaluators (`nas/`)
* **Multi-Stream Parallel Search (`SearchEvaluator`):** Preloads datasets directly into GPU VRAM as normalized tensors and trains multiple candidate architectures concurrently using `ThreadPoolExecutor` with isolated `torch.cuda.Stream` contexts and `bfloat16` AMP.
* **Full Training Pipeline (`RealEvaluator`):** Supports Nesterov SGD, linear warmup + Cosine Annealing LR, Exponential Moving Average (**EMA**), **AutoAugment**, **AugMix**, **RandomErasing**, **Mixup / CutMix**, and horizontal-flip **Test-Time Augmentation (TTA)**.
* **ImageNet Scalability (`ImageNet.py`):** Includes an optional **FFCV**-based evaluator with a tiered storage manager (Local SSD $\rightarrow$ RAM `/dev/shm` $\rightarrow$ Source) and `OneCycleLR` + `float16` mixed precision.

---
## Hybrid Proxy System & Loss-Slope Analysis

Evaluating every candidate architecture from scratch on a GPU is computationally prohibitive. **CMA-NAS** addresses this with a **two-stage evaluation curriculum** and a **trajectory-aware scoring mechanism**:

### 1. Two-Stage Evaluation Curriculum
* **Stage 1 — Zero-Cost Exploration (First 50% of Iterations):** `UniversalCMA` relies exclusively on the fast zero-cost proxy (`eval_budget = 0`), rapidly filtering out malformed topologies and converging toward structurally sound, high-gradient-flow regions of the search space.
* **Stage 2 — GPU-Accelerated Refinement (Remaining 50%):** Top unevaluated candidates are dispatched in parallel to `SearchEvaluator` for short-horizon training, caching real performance metrics in a hash-indexed `knowledge_archive` to prevent redundant evaluations.

### 2. Composite Zero-Cost Proxy Cost
Every candidate architecture is scored without training data using a weighted combination of three signals:

$$\text{Cost}_{\text{proxy}} = (1 - \alpha)\,\text{Cost}_{\text{heuristic}} + \alpha\,\text{Cost}_{\text{SynFlow}} + \text{Penalty}_{\text{params}} \quad (\alpha = 0.4)$$

* **Topological Heuristic ($\text{Cost}_{\text{heuristic}}$):** Traces active DAG paths to detect dead-end branches, enforces early downsampling, penalizes degenerate patterns (consecutive pooling, stem violations, repeated $1\times 1$ spam, `AvgPool` $\rightarrow$ `MBConv` transitions), balances `MBConv` density, and applies a Gaussian reward targeting a $4\times 4$ to $8\times 8$ final spatial resolution.
* **SynFlow Gradient Flow ($\text{Cost}_{\text{SynFlow}}$):** Initializes all weights to $1.0$ and runs a single data-free forward/backward pass to compute $\log\left(1 + \sum |\theta \odot \nabla_\theta \mathcal{L}|\right)$, identifying architectures with strong synaptic flow and minimal layer-collapse risk.
* **Adaptive Parameter Budget ($\text{Penalty}_{\text{params}}$):** Applies zero penalty when parameter count $C_{\text{real}} \le C_{\text{target}}$, and a linearly scaled penalty above the target: $10 \times \frac{|C_{\text{real}} - C_{\text{target}}|}{|C_{\text{max}} - C_{\text{target}}|}$.

### 3. Loss-Slope Trajectory Bonus
Short-horizon training (e.g., 25–30 epochs) naturally favors shallow, fast-saturating networks over deeper architectures that converge slower initially but achieve higher final accuracy. To counter this **short-horizon bias**, `NASProblem` analyzes the late-epoch training loss trajectory:

1. Extracts the final 25% of the loss curve (minimum 5 epochs).
2. Fits a 1st-degree linear regression (`np.polyfit`) to measure the loss slope $m$.
3. Computes a bounded trajectory bonus using a hyperbolic tangent scaling:

$$\text{Bonus}_{\text{slope}} = 4.0 \cdot \tanh(-m \cdot 60.0)$$

4. Combines proxy quality, validation accuracy, and learning momentum into the final archived cost:

$$\text{Cost}_{\text{final}} = \text{Cost}_{\text{proxy}} - \text{Acc}_{\text{val}} - \text{Bonus}_{\text{slope}}$$

Architectures that are still actively descending at the end of the search budget receive a strong positive bonus, while models that plateau early are deprioritized.

---
## Experimental Results

Architectures discovered by the CMA-NAS pipeline and trained with the full evaluation suite (`RealEvaluator` with EMA, AutoAugment, AugMix, Mixup/CutMix, and TTA) achieved the following peak test accuracies:

| Dataset | Input Size | Peak Test Accuracy | Training Pipeline |
| :--- | :---: | :---: | :--- |
| **CIFAR-10** | $32 \times 32$ | **97.55%** | EMA + AutoAugment + AugMix + Mixup/CutMix + TTA |
| **CIFAR-100** | $32 \times 32$ | **83.06%** | EMA + AutoAugment + AugMix + Mixup/CutMix + TTA |

> **Note on Full ImageNet-1K & Checkpoints:**
> * Although the repository includes a complete, FFCV-accelerated ImageNet-1K evaluation pipeline (`nas/ImageNet.py`) with tiered SSD/RAM storage management to demonstrate large-scale readiness, full-scale ImageNet-1K benchmarking was not executed due to independent research compute and GPU-hour constraints.
> * Pretrained checkpoint files are excluded from this repository due to size constraints. New architectures can be discovered and trained end-to-end using the pipeline below.

---

## Repository Structure

```text
CMA-NAS/
├── config.py                     # Global hyperparameters, hardware & path settings
├── requirements.txt              # Python dependencies
├── cma_core/                     # Problem-agnostic metaheuristic engine
│   ├── __init__.py
│   ├── CMA.py                    # UniversalCMA solver (Search / Escape / Synchronize)
│   └── optimization_problem.py   # Abstract base class for optimization problems
├── nas/                          # Neural Architecture Search & evaluators
│   ├── NAS.py                    # NASProblem, SynFlow proxy, search & train entrypoints
│   ├── builder.py                # Dynamic PyTorch model builder (MBConv, SE, DropPath)
│   ├── search_evaluator.py       # Multi-stream VRAM-resident parallel search evaluator
│   ├── evaluator.py              # Full-training pipeline (EMA, Mixup/CutMix, AugMix)
│   ├── ImageNet.py               # Optional FFCV-based ImageNet evaluator
│   └── jit_test.py               # TorchScript (JIT) inference & accuracy benchmark script
└── examples/                     # Proof of generality for UniversalCMA
    └── problem.py                # Numba-accelerated TSP
```

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/CMA-NAS.git
   cd CMA-NAS
   ```

2. Install the core dependencies:
   ```bash
   pip install -r requirements.txt
   ```

*(Optional)* For large-scale ImageNet evaluation via `nas/ImageNet.py`, install [FFCV](https://ffcv.io/) on a Linux environment.

---

## Usage

### 1. Configure Hyperparameters
Adjust dataset settings (`NUM_CLASSES = 10` for CIFAR-10 or `100` for CIFAR-100), parameter targets (`TARGET_PARAMS`), parallel GPU workers (`NAS_PARALLEL_JOBS`), and checkpoint paths inside `config.py`.

### 2. Run Architecture Search & Full Training
Execute the end-to-end NAS search and final training pipeline from the repository root:

```bash
python -m nas.NAS
```

* `search()` runs `UniversalCMA` over `NASProblem` and saves the discovered `arch_matrix` and initial state to `Config.ARCH_PATH` (`./checkpoints/nas_model.pth`).
* `train()` rebuilds the model from the saved `arch_matrix` (preserving `DropPath` behavior) and launches full training via `RealEvaluator`, saving periodic checkpoints every 50 epochs and the final model as `finished.pth`.

### 3. TorchScript Inference Testing
To evaluate an exported TorchScript (`.pt`) model on CIFAR-100 or a single image:

```bash
python -m nas.jit_test
```

---

## Extending CMA to Other Domains

`UniversalCMA` is not restricted to NAS. To apply it to a new optimization problem, subclass `cma_core.optimization_problem.OptimizationProblem` and implement the six required methods (`create_individual`, `calculate_cost`, `crossover`, `mutate`, `local_search`, `update_global_knowledge`).

See `examples/problem.py` for a complete **Traveling Salesperson Problem (TSP)** implementation featuring Numba-JIT accelerated OX/PMX crossover, 2-Opt local search, Or-Opt with reversal, and Double-Bridge (4-Opt) perturbations.