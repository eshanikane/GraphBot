# GraphBot: Graph-Based Botnet Detection on CTU-13

A pipeline that detects botnet hosts in the [CTU-13](https://www.stratosphereips.org/datasets-ctu13) network-traffic dataset by turning each scenario's NetFlow records into a host communication graph. It compares classical machine learning on graph-derived node features against graph neural networks (GNNs), in the spirit of the [BotChase](BotChase_Graph-Based_Bot_Detection_Using_Machine_Learning.pdf) paper.

## How it works

1. **Ingest:** load each scenario's `.binetflow` file (`src/data_loader.py`).
2. **Build graphs:** hosts become nodes and flows become weighted directed edges (`src/graph_builder.py`).
3. **Extract features:** per-node graph features such as degree, centrality and spectral measures (`src/feature_extractor.py`).
4. **Train and evaluate** (`src/evaluator.py`):
   - Classical models: Random Forest and XGBoost (`src/classical_models.py`)
   - GNNs: GCN and GraphSAGE, built with PyTorch Geometric (`src/gnn_models.py`)
   - **Leave-One-Scenario-Out (LOSO)** cross-validation over the 13 scenarios
   - A **BotChase comparison** on Scenario 9
5. **Visualize:** communication graphs, feature importance, confusion matrices, ROC/PR curves, t-SNE and a LOSO heatmap (`src/visualizer.py`).

## Repository layout

```
main.py                      # runs the full pipeline
generate_all_comm_graphs.py  # 13-panel communication graph figure
src/                         # data loading, graphs, features, models, evaluation, plots
results/                     # LOSO and BotChase CSVs, figures/
DAL_MiniProject (1).ipynb    # exploratory notebook
*.pdf, *.docx                # reference paper, reports, slides
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

PyTorch Geometric may need extra install steps for your platform. See its [installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). The pipeline uses Apple Silicon MPS or CUDA when available, and falls back to CPU otherwise.

## Dataset

The CTU-13 dataset (about 2 GB) is **not** included in this repo. Download it from the [Stratosphere Lab](https://www.stratosphereips.org/datasets-ctu13) and extract it so that each scenario sits in its own numbered folder (`1/` to `13/`) containing a `.binetflow` file.

Pass its location with `--dataset-path` (or set the `CTU13_DATASET_PATH` environment variable). The default is `./CTU-13-Dataset`.

## Usage

```bash
python main.py --dataset-path /path/to/CTU-13-Dataset   # full pipeline: features, LOSO, BotChase comparison, figures
python generate_all_comm_graphs.py    # needs results/feature_cache.pkl from a previous run
```

The first run extracts features and caches them to `results/feature_cache.pkl`. Later runs reuse the cache.

## Results

Mean ± std across the 13 LOSO folds (from `results/loso_summary.csv`):

| Model | F1 | Recall | ROC AUC |
|---|---|---|---|
| Random Forest | 0.027 ± 0.045 | 0.015 ± 0.026 | 0.761 ± 0.266 |
| XGBoost | 0.127 ± 0.244 | 0.200 ± 0.334 | 0.795 ± 0.242 |
| GCN | 0.137 ± 0.229 | 0.917 ± 0.272 | 0.870 ± 0.226 |
| GraphSAGE | 0.158 ± 0.224 | 0.999 ± 0.002 | 0.979 ± 0.036 |

On the Scenario 9 BotChase comparison (`results/botchase_comparison.csv`), GCN reaches F1 0.849 and GraphSAGE reaches F1 0.756. Random Forest and XGBoost both score below 0.07.

The GNNs recover almost all bots but at low precision. Bots are extremely rare, so the classical models are highly accurate yet miss most of them.

Figures are in [`results/figures/`](results/figures).

## Notes on the reports

The papers in this repo (`graphbot.pdf`, `graphbot (1).pdf`, `botnet_report.docx`) were written at different stages. The numbers above come from the code and CSVs in this repo.

- **Model settings:** the code uses Random Forest with 200 trees (class-balanced), XGBoost with 200 estimators, and 2-layer GCN/GraphSAGE models with 64 hidden units trained for 100 epochs at learning rate 0.01. The draft paper lists different settings (300 trees, 128 hidden units, 200 epochs).
- **Draft paper claims:** its results tables are still placeholders (`XX.XX`). It states that GNNs outperform classical models on nearly every metric, keep a low false-positive rate and maintain high precision. The CSVs support only part of this:
  - GNNs have much higher recall and ROC AUC. GraphSAGE has the best ROC AUC (0.979) and the highest F1 (0.158).
  - Precision is low (about 0.10) and F1 varies widely between scenarios, so the false-positive rate is not low. Random Forest and XGBoost have higher raw accuracy.
- **Older report:** `botnet_report.docx` covers an earlier Random Forest/XGBoost-only mini-project on a 500-row sample, so its figures (F1 about 0.9) don't apply to the full LOSO evaluation.
