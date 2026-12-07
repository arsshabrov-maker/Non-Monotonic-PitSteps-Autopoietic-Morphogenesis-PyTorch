# 🧬 Non-Monotonic Pit-Step Activations, Autopoietic Triangle Morphogenesis & Per-Neuron Relational Pairs in PyTorch

**Author:** Arsenii Shabrov  
**Framework:** PyTorch, Scikit-Learn, NumPy  
**Previous Repositories:**  
* [Tensor Forge: Visual AI Architecture Sandbox & PyTorch Game](https://github.com)  
* [Backpropagation-Free 2D Geometric Topologies in PyTorch](https://github.com)  
* [Multi-Pass Inner Dialogue & Dynamic Routing in PyTorch](https://github.com)

---

## 📌 Overview

This repository consolidates four distinct experimental architectures and activation mechanisms tested against **parameter-matched Standard MLP** baselines across multiple random seeds:

1. **Symmetric Pit-Step Activation (`Sym Pit-Steps`) & 3-Pass Shelf-Shift Dialogue:** A symmetric non-monotonic activation around zero ($f(-z) = f(z)$) featuring a central pit (`-1`), intermediate plateaus (`0`), and outer upper shelves (`+1`) with a small leaky slope (`0.05z`), paired with multi-pass expert dialogue initialized across shifted shelves.
2. **Autopoietic Triangle-Hub Morphogenesis (`W3` Crystals + Structural Freezing):** Inspired by Maturana & Varela's *Autopoiesis* and Conway's *Game of Life*, the network incrementally grows 4-node resonant triangle crystals (3 perimeter vertices + 1 central hub) per task, freezes past crystals (`requires_grad = False`), and prunes weak resonant edges.
3. **Per-Neuron Unique Algebraic Pairs `(a, b)` & Child Weight Recombination:** Assigns each neuron unique input index pairs $(a, b)$ computing balanced ratios $\frac{a}{|b|+\epsilon} + \frac{b}{|a|+\epsilon}$, differences $a - b$, distances $|a - b|$, and products $a \cdot b$, followed by algebraic child weight spawning.
4. **Rational Division Layers (`x / w ± b` and `w / x ± b`):** Multi-epoch ablation (`60`, `140`, `250` epochs) comparing standard multiplication against element-wise division and bias sign inversion.

---

## 📊 Experimental Results

### Study 1: Symmetric Pit-Step Activation Across 10 Tasks × 5 Seeds (300 Runs)

Benchmarked on 10 tasks (nonlinear spirals, noisy moons, medical diagnosis, Digits `8×8`, chaotic forecasting `+5 steps`, multi-step parity logic, OOD scale shift `×2.5`, `30%` sensor dropout, and split continual learning):

| Architecture + Activation | Overall Mean (10 Tasks) | Parity Logic (`07`) | OOD Scale `×2.5` (`08`) | Future Chaos `+5` (`06`) | Digits `8×8` (`05`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Pass Shelf-Shift + `Sym Pit-Steps`** | **`84.40%`** | `73.30%` | **`94.20%`** | `58.64%` | `97.16%` |
| **2-Pass Interval Edges + `Sym Pit-Steps`** | **`83.49%`** | **`83.80%`** | `85.80%` | `57.38%` | `95.96%` |
| **2-Pass Dialogue Mean + `Sym Pit-Steps`** | `83.43%` | `68.10%` | `92.20%` | `58.37%` | `97.24%` |
| **Standard MLP (`GELU` Baseline)** | `83.41%` | `61.20%` | `92.60%` | `56.92%` | `96.89%` |
| **2-Pass Dialogue Ring + `Sym Pit-Steps`** | `83.25%` | `67.10%` | `92.10%` | **`59.10%`** | `97.20%` |
| **Single MLP + `Sym Pit-Steps`** | `82.00%` | `65.70%` | `86.50%` | `57.83%` | **`97.60%`** |

### Study 2: Autopoietic Triangle-Hub (`W3`) Continual Learning (Split-Digits `8×8`, No Replay)

Strict parameter parity (`17,578` vs `17,610` parameters) across 5 sequential binary tasks without experience replay (3 random seeds):

| Sequential Stage | Frozen Autopoietic Triangles (`W3`) | Equal-Param Standard MLP |
| :--- | :---: | :---: |
| After Task 1 (Classes `0..1`) | `20.07% ± 0.10%` | `21.26% ± 0.46%` |
| After Task 2 (Classes `0..3`) | **`34.96% ± 2.72%`** | `19.70% ± 0.28%` |
| After Task 3 (Classes `0..5`) | **`48.37% ± 3.58%`** | `20.30% ± 0.10%` |
| After Task 4 (Classes `0..7`) | **`53.93% ± 4.39%`** | `19.93% ± 0.10%` |
| **After Task 5 (All Classes `0..9`)** | **`58.74% ± 2.78%`** | `19.26% ± 0.10%` |

*(Note: Without structural freezing of grown crystals, cumulative accuracy drops to `19.11%`, confirming that freezing past modules is the primary mechanism preventing catastrophic interference).*

### Study 3: Per-Neuron Relational Pairs `(a, b)` & Rational Division Ablations

* **Per-Neuron Unique Pairs `(a, b)` (`1,106` params):** Achieves `97.20% ± 1.17%` on `Breast Cancer` vs. `97.62% ± 1.05%` for parameter-matched `Standard MLP` (`1,082` params).
* **Rational Division (`x/w ± b` vs `w/x ± b`, `1,738` params, 250 epochs):** `Standard MLP` (`98.04%`) outperforms `x/(|w|+ε) ± b` (`96.78%`) and `w/(|x|+ε) ± b` (`81.96%`), while bias sign inversion (`+b` vs `-b`) yields identical accuracy due to symmetric zero-centered optimization.

---

## 🚀 Quick Start

```bash
git clone https://github.com
cd Non-Monotonic-PitSteps-Autopoietic-Morphogenesis-PyTorch
pip install torch scikit-learn numpy
python experimental_suite.py
```
