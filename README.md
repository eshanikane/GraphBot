# GraphBot: Graph-Based Botnet Detection on CTU-13

A pipeline that detects botnet hosts in the [CTU-13](https://www.stratosphereips.org/datasets-ctu13) network-traffic dataset by turning each scenario's NetFlow records into a host communication graph. It compares classical machine learning on graph-derived node features against graph neural networks (GNNs), in the spirit of the [BotChase](BotChase_Graph-Based_Bot_Detection_Using_Machine_Learning.pdf) paper.

## How it works

1. **Ingest:** load each scenario's `.binetflow` file (`src/data_loader.py`).
2. **Build graphs:** hosts become nodes and flows become weighted directed edges (`src/graph_builder.py`). A host is labelled a bot only if it is the infected endpoint (source of a `From-Botnet` flow or destination of a `To-Botnet` flow), not every host a bot talked to.
3. **Extract features:** per-node graph features such as degree, centrality and spectral measures (`src/feature_extractor.py`).
4. **Train and evaluate** (`src/evaluator.py`):
   - Classical models: Random Forest and XGBoost (`src/classical_models.py`)
   - GNNs: GCN and GraphSAGE, built with PyTorch Geometric (`src/gnn_models.py`)
   - **Leave-One-Scenario-Out (LOSO)** cross-validation over the 13 scenarios. All four models use the same protocol: train on the other 12 scenarios, test on every host of the held-out one
   - A **BotChase comparison** on Scenario 9
5. **Visualize:** communication graphs, feature importance, confusion matrices, ROC/PR curves, t-SNE and a LOSO heatmap (`src/visualizer.py`).

## Repository layout

```
main.py                      # runs the full pipeline
generate_all_comm_graphs.py  # 13-panel communication graph figure
relabel_cache.py             # migrates an old feature cache to the corrected labels
src/                         # data loading, graphs, features, models, evaluation, plots
results/                     # LOSO and BotChase CSVs, figures/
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
python generate_all_comm_graphs.py    # needs results/feature_cache_v2.pkl from a previous run
```

The first run extracts features and caches them to `results/feature_cache_v2.pkl`. Later runs reuse the cache.

## Results

**The CSVs and figures currently in `results/` were produced before two fixes and are out of date:**

1. Bot labels were wrong. Every host that a bot contacted (DNS and web servers) was also labelled a bot, e.g. 14,406 "bots" in Scenario 9 where CTU-13 documents 10 infected hosts.
2. The GNNs were trained and tested inside a single scenario, while Random Forest and XGBoost were tested on unseen scenarios, so the two groups were not comparable.

Re-run the pipeline to regenerate `results/loso_results.csv`, `results/loso_summary.csv`, `results/botchase_comparison.csv` and `results/figures/` (the first run builds the cache and the GNN training on 12 graphs per fold is slow on a laptop). With the corrected labels each scenario has only 1 to 10 infected hosts, so per-scenario metrics are very noisy and precision/F1 will be low; report the mean and spread across folds.

## Notes on the reports

The papers in this repo (`graphbot.pdf`, `graphbot (1).pdf`, `botnet_report.docx`) were written at different stages and their numbers do not come from the corrected pipeline. The draft paper's results tables are still placeholders and its hyperparameters (300 trees, 128 hidden units, 200 epochs) differ from the code (200 trees, 64 hidden units, 100 epochs). `botnet_report.docx` covers an earlier Random Forest/XGBoost-only mini-project on a 500-row sample. See `PAPER_RESULTS_DRAFT.md`.
