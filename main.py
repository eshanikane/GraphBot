import os
import argparse
import pickle
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import torch

from src.evaluator import load_and_cache_all_scenarios, run_loso_evaluation, run_botchase_comparison
from src.classical_models import get_random_forest_model, get_xgboost_model
from src.visualizer import (
    plot_communication_graph,
    plot_feature_importance,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_pr_curves,
    plot_tsne,
    plot_loso_heatmap
)

def main():
    parser = argparse.ArgumentParser(description='GraphBot botnet detection pipeline')
    parser.add_argument('--dataset-path', default=os.environ.get('CTU13_DATASET_PATH', './CTU-13-Dataset'),
                        help='Folder containing CTU-13 scenario folders 1..13 (default: ./CTU-13-Dataset or $CTU13_DATASET_PATH)')
    args = parser.parse_args()

    print("==================================================")
    print("          GraphBot Botnet Detection Pipeline      ")
    print("==================================================")
    
    # 1. Define Paths
    dataset_path = args.dataset_path
    results_dir = './results/'
    figures_dir = os.path.join(results_dir, 'figures')
    cache_path = os.path.join(results_dir, 'feature_cache_v2.pkl')
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    # Check GPU availability
    device_name = "CPU"
    if torch.backends.mps.is_available():
        device_name = "Apple Silicon MPS (GPU)"
    elif torch.cuda.is_available():
        device_name = "CUDA (GPU)"
    print(f"Device configuration: Using {device_name} for PyTorch Geometric.")
    
    # 2. Extract features and Cache all scenarios
    print("\n--- Phase 1: Data Ingestion and Feature Caching ---")
    cache = load_and_cache_all_scenarios(dataset_path, cache_path)
    
    # 3. Run LOSO Cross Validation
    print("\n--- Phase 2: Running Leave-One-Scenario-Out (LOSO) Cross-Validation ---")
    df_results, df_summary, vis_data = run_loso_evaluation(cache, results_dir)
    
    print("\nLOSO Evaluation Completed. Summary Table:")
    print(df_summary.to_string(index=False))
    
    # 4. Run BotChase Comparison
    print("\n--- Phase 3: Running BotChase Comparison (Test Scenario 9) ---")
    df_bc = run_botchase_comparison(cache, results_dir)
    print("\nBotChase Comparison Table:")
    print(df_bc.to_string(index=False))
    
    # 5. Figure Generation (Phase 4)
    print("\n--- Phase 4: Generating Scientific Figures ---")
    
    # Representative scenario for graphs, curves, and t-SNE (Scenario 9)
    scen9_data = cache[9]
    G_9 = scen9_data['graph']
    X_9_raw = scen9_data['raw']
    X_9_norm = scen9_data['norm']
    y_9 = scen9_data['labels']
    
    # All four models are evaluated on the whole Scenario 9 graph (held out in LOSO),
    # so predictions are taken directly from the LOSO evaluation.
    models_order = ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE']
    y_trues_plot = {m: vis_data[9]['preds'][m][0] for m in models_order}
    y_probs_plot = {m: vis_data[9]['preds'][m][1] for m in models_order}
    y_preds_plot = {m: vis_data[9]['preds'][m][2] for m in models_order}
    
    # Refit the classical models on scenarios != 9 only to read their feature importances
    train_scenarios = [s for s in cache.keys() if s != 9]
    X_train = pd.concat([cache[s]['norm'] for s in train_scenarios], axis=0).values
    y_train = pd.concat([cache[s]['labels'] for s in train_scenarios], axis=0).values
    rf = get_random_forest_model()
    rf.fit(X_train, y_train)
    xgb = get_xgboost_model(y_train)
    xgb.fit(X_train, y_train)
    
    # 5c. Plot Feature Importances
    print("Generating Figure: Feature Importance Chart...")
    rf_importances = rf.feature_importances_
    xgb_importances = xgb.feature_importances_
    feature_names = ['ID', 'OD', 'IDW', 'ODW', 'PR', 'CC', 'BC', 'EC']
    plot_feature_importance(rf_importances, xgb_importances, feature_names, os.path.join(figures_dir, 'feature_importance'))
    
    # 5d. Plot Communication Graph
    print("Generating Figure: Communication Graph...")
    plot_communication_graph(G_9, os.path.join(figures_dir, 'communication_graph'))
    
    # 5e. Plot Confusion Matrices
    print("Generating Figure: Confusion Matrices Grid...")
    plot_confusion_matrices(y_trues_plot, y_preds_plot, ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE'], os.path.join(figures_dir, 'confusion_matrices'))
    
    # 5f. Plot ROC and Precision-Recall Curves
    print("Generating Figures: ROC and PR Curves...")
    plot_roc_curves(y_trues_plot, y_probs_plot, ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE'], os.path.join(figures_dir, 'roc_curves'))
    plot_pr_curves(y_trues_plot, y_probs_plot, ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE'], os.path.join(figures_dir, 'pr_curves'))
    
    # 5g. Plot t-SNE raw vs GraphSAGE embedding
    print("Generating Figure: t-SNE projection...")
    sage_embs = vis_data[9]['sage_embeddings']
    plot_tsne(X_9_norm, sage_embs, y_9, os.path.join(figures_dir, 'tsne_projection'))
    
    # 5h. Plot Heatmap of LOSO F1-Scores
    print("Generating Figure: LOSO F1 Heatmap...")
    plot_loso_heatmap(df_results, os.path.join(figures_dir, 'loso_heatmap'))
    
    print("\nAll Figures and CSV outputs generated successfully under ./results/!")
    print("Pipeline execution complete.")

if __name__ == '__main__':
    main()
