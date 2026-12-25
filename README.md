# Decision Trees from Scratch & Tree Ensemble Benchmark

A clean, reproducible Python implementation demonstrating the mathematical foundations of decision tree learning—Shannon entropy, dataset partitioning, and information gain—alongside a cross-validated benchmark comparing **Single Decision Trees**, **Random Forests (bagging)**, and **XGBoost (gradient boosting)**.
![Model Comparison: ROC Curves and Top 10 Feature Importances](figures/model_comparison_300dpi.png)
## Mathematical Foundation

At each internal node containing target labels $y$, purity is measured via binary Shannon entropy:

$$H(p_1) = -p_1 \log_2(p_1) - (1 - p_1) \log_2(1 - p_1)$$

where $p_1$ is the proportion of positive-class examples. Candidate splits are ranked by **Information Gain**:

$$IG = H(p_1^{\text{node}}) - \left( w^{\text{left}} H(p_1^{\text{left}}) + w^{\text{right}} H(p_1^{\text{right}}) \right)$$

The algorithm selects the feature maximizing $IG$ at each node until stopping criteria (e.g., `max_depth` or pure nodes) are reached.

## Repository Structure

- `src/decision_tree_benchmark.py` — Pure NumPy core functions (`compute_entropy`, `split_dataset`, `compute_information_gain`, `get_best_split`), 5-fold stratified cross-validation benchmark on `sklearn.datasets.load_breast_cancer`, and 300 DPI matplotlib visualisation (`figures/model_comparison_300dpi.png`).
- `requirements.txt` — Exact dependencies for reproducible execution.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Install dependencies:
pip install -r requirements.txt
# Run the demo, benchmark, and generate 300 DPI plot:
python src/decision_tree_benchmark.py
