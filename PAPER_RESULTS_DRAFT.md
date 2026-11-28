# Draft: results tables and reworded claims for the paper

> **Out of date.** The numbers below come from the earlier run that used incorrect bot labels and a non-comparable GNN protocol (see README). Re-run `main.py` and regenerate these tables from the new CSVs before using them.

All values are means over the 13 leave-one-scenario-out (LOSO) folds, taken from `results/loso_results.csv` and `results/loso_summary.csv`. Metrics are percentages (0-100) except times. Standard deviations across folds are large (see `results/loso_summary.csv`), so differences between models should be read with care.

## Table V: Overall model performance across CTU-13 scenarios

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Inference Time (ms) |
|---|---|---|---|---|---|---|---|
| Random Forest | 98.79 | 60.51 | 1.52 | 2.73 | 76.06 | 21.87 | 220.47 |
| XGBoost | 98.57 | 20.53 | 19.99 | 12.68 | 79.50 | 16.29 | 241.71 |
| GCN | 81.01 | 9.64 | 91.69 | 13.73 | 86.95 | 8.06 | 9588.02 |
| GraphSAGE | 88.01 | 10.58 | 99.88 | 15.84 | 97.85 | 25.26 | 6658.71 |

## Table VI: LOSO classification accuracy (%)

| Scenario | Random Forest | XGBoost | GCN | GraphSAGE |
|---|---|---|---|---|
| 1 | 99.31 | 99.29 | 95.76 | 89.11 |
| 2 | 99.62 | 99.61 | 87.06 | 88.29 |
| 3 | 93.86 | 93.75 | 18.19 | 88.44 |
| 4 | 99.68 | 98.90 | 93.16 | 71.94 |
| 5 | 99.56 | 99.48 | 91.91 | 80.27 |
| 6 | 98.53 | 98.41 | 92.95 | 83.60 |
| 7 | 99.96 | 99.83 | 93.29 | 97.64 |
| 8 | 99.87 | 97.89 | 93.33 | 87.10 |
| 9 | 96.08 | 96.19 | 98.67 | 97.48 |
| 10 | 99.97 | 99.90 | 98.96 | 97.92 |
| 11 | 99.97 | 99.82 | 93.53 | 98.27 |
| 12 | 98.45 | 98.43 | 3.14 | 68.41 |
| 13 | 99.46 | 99.86 | 93.12 | 95.66 |

## Table VI-b (suggested addition): LOSO F1-score (%)

Accuracy is dominated by the benign majority class, so F1 is more informative here. This matches the heatmap in Fig. 7.

| Scenario | Random Forest | XGBoost | GCN | GraphSAGE |
|---|---|---|---|---|
| 1 | 0.24 | 1.28 | 0.39 | 11.17 |
| 2 | 0.84 | 5.22 | 5.37 | 6.00 |
| 3 | 0.01 | 0.02 | 13.06 | 51.53 |
| 4 | 3.52 | 36.33 | 8.55 | 2.23 |
| 5 | 1.08 | 0.00 | 9.65 | 4.31 |
| 6 | 0.25 | 0.47 | 29.45 | 15.22 |
| 7 | 10.53 | 8.57 | 1.54 | 4.26 |
| 8 | 0.40 | 0.07 | 3.69 | 1.98 |
| 9 | 0.21 | 6.44 | 85.53 | 75.68 |
| 10 | 3.64 | 14.41 | 4.20 | 2.14 |
| 11 | 14.29 | 5.13 | 0.73 | 2.68 |
| 12 | 0.14 | 0.13 | 3.11 | 8.97 |
| 13 | 0.35 | 86.81 | 13.22 | 19.80 |

## Table VII: Training time comparison

| Model | Training Time (s) | Inference Time (ms) |
|---|---|---|
| Random Forest | 64.43 | 220.47 |
| XGBoost | 6.24 | 241.71 |
| GCN | 961.85 | 9588.02 |
| GraphSAGE | 390.22 | 6658.71 |

## Suggested rewording of claims

Replace the claims on the left with the versions on the right.

| Draft claim | Suggested wording (supported by the results) |
|---|---|
| "GNNs substantially outperform conventional classifiers" (abstract, Sec. VI-A, VI-K) | "GNNs detect far more botnet hosts than the classical models: GraphSAGE reaches 99.9% mean recall and 97.9% ROC-AUC, versus 1.5% recall (Random Forest) and 20.0% recall (XGBoost). This comes at the cost of low precision (about 10%)." |
| "GraphSAGE demonstrates the highest classification accuracy" | "Random Forest and XGBoost have the highest raw accuracy (about 98.6-98.8%) because benign hosts dominate. GraphSAGE has the highest ROC-AUC, PR-AUC, recall and mean F1." |
| "low false-positive rate" / "high precision across a wide range of recall values" (Sec. VI-D, VI-F) | "GNNs flag many benign hosts as bots (mean precision about 10%), so they are better suited as a high-recall first-stage filter than a standalone alarm." |
| "GNNs maintain significantly more stable performance across scenarios" (Sec. VII-C) | "Performance varies widely across scenarios for every model (F1 standard deviation about 0.22-0.24 for the GNNs). GNNs perform best on Scenarios 3 and 9 (Neris/Rbot)." Adjust the scenario discussion to match Table VI-b. |
| "GraphSAGE exhibits the strongest cross-scenario generalisation" | "GraphSAGE achieves the best mean ROC-AUC (97.9%) and recall across unseen scenarios, with the smallest ROC-AUC spread (std 3.6%)." |
| "Random Forest and XGBoost demonstrated competitive performance" | "Random Forest and XGBoost reach high accuracy but miss most bots (recall 1.5% and 20.0%) under LOSO. They train much faster (6-64 s vs 390-962 s)." |
| "GNNs learn highly discriminative embeddings" (t-SNE) | Keep only if Fig. 8 shows clear separation. Describe it as qualitative evidence for Scenario 9. |
| Hyperparameters in Table IV | Match the code: Random Forest 200 trees (class-balanced); XGBoost 200 estimators with scale_pos_weight; GCN and GraphSAGE with 2 layers, 64 hidden units, dropout 0.5, 100 epochs, learning rate 0.01, weight decay 5e-4. |
| "Ubuntu / Xeon / Tesla T4" (Table III) | Update to the machine the experiments actually ran on (the code targets Apple Silicon MPS or CUDA). |
| Table II (CTU-13 summary) "Train/Test" column | The code uses LOSO across all 13 scenarios, not a fixed 10/3 split. Change the column to "Held-out in LOSO" or remove it. |
