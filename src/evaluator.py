import os
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, auc
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from src.data_loader import get_binetflow_files, load_scenario_data
from src.graph_builder import build_scenario_graph
from src.feature_extractor import extract_node_features
from src.classical_models import get_random_forest_model, get_xgboost_model
from src.gnn_models import prepare_pyg_data, train_and_evaluate_gnn

def safe_roc_auc(y_true, y_prob):
    """
    Computes ROC AUC safely, returning 0.5 or NaN if only one class is present in y_true.
    """
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return 0.5

def safe_pr_auc(y_true, y_prob):
    """
    Computes Precision-Recall AUC safely.
    """
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        return auc(recall, precision)
    except Exception:
        return 0.0

def load_and_cache_all_scenarios(dataset_path, cache_path):
    """
    Scans the dataset path, constructs graphs, extracts features, and caches them.
    If the cache file exists, loads from cache to avoid expensive recalculations.
    """
    cache = {}
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}...")
        try:
            with open(cache_path, 'rb') as f:
                cache = pickle.load(f)
            print("Successfully loaded cache.")
        except Exception as e:
            print(f"Failed to load cache: {e}. Recomputing...")
            cache = {}
            
    files_map = get_binetflow_files(dataset_path)
    
    for scenario_id in sorted(files_map.keys()):
        if scenario_id in cache:
            print(f"Scenario {scenario_id} already cached.")
            continue
            
        print(f"\n--- Processing Scenario {scenario_id} ---")
        file_path = files_map[scenario_id]
        print(f"Reading file: {file_path}")
        df = load_scenario_data(file_path)
        
        print("Building graph...")
        G = build_scenario_graph(df)
        
        print(f"Graph stats: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        
        print("Extracting features...")
        df_raw, df_norm, s_labels = extract_node_features(G)
        
        cache[scenario_id] = {
            'graph': G,
            'raw': df_raw,
            'norm': df_norm,
            'labels': s_labels
        }
        
        # Save cache after each scenario is processed to prevent losing progress
        print(f"Updating feature cache file at {cache_path}...")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(cache, f)
            
    return cache

def run_loso_evaluation(cache, results_dir):
    """
    Runs Leave-One-Scenario-Out evaluation.
    For each test scenario:
      - Train classical models on the other 12 scenarios combined.
      - Train GNNs on an 80/20 node split within the test scenario graph.
    """
    os.makedirs(results_dir, exist_ok=True)
    raw_results = []
    
    # Store predictions and labels for visualization (ROC/PR curves, t-SNE, Confusion Matrices)
    # We will use a representative scenario (e.g. Scenario 9) or compile aggregated stats
    vis_data = {}
    
    scenarios = sorted(cache.keys())
    
    for test_idx, test_scenario in enumerate(scenarios):
        print(f"\n==================================================")
        print(f"LOSO Fold: Test Scenario {test_scenario} (Fold {test_idx + 1}/13)")
        print(f"==================================================")
        
        # 1. Prepare Test Data
        test_data = cache[test_scenario]
        G_test = test_data['graph']
        X_test_raw = test_data['raw']
        X_test_norm = test_data['norm']
        y_test = test_data['labels']
        
        # MinMax scaler for classical models (if needed, but RF/XGB are tree-based and scaling doesn't affect them)
        X_test_norm_np = X_test_norm.values
        y_test_np = y_test.values
        
        # Save data for visualizer later (e.g., from scenario 9)
        vis_data[test_scenario] = {
            'graph': G_test,
            'raw': X_test_raw,
            'norm': X_test_norm,
            'labels': y_test,
            'preds': {}
        }
        
        # 2. Train and Evaluate Classical Models (RF and XGBoost)
        # Train dataset is the combination of all OTHER scenarios
        train_scenarios = [s for s in scenarios if s != test_scenario]
        
        X_train_list = []
        y_train_list = []
        for ts in train_scenarios:
            X_train_list.append(cache[ts]['norm'])
            y_train_list.append(cache[ts]['labels'])
            
        X_train_combined = pd.concat(X_train_list, axis=0)
        y_train_combined = pd.concat(y_train_list, axis=0)
        
        X_train_np = X_train_combined.values
        y_train_np = y_train_combined.values
        
        # --- Random Forest ---
        print("Training Random Forest...")
        rf_model = get_random_forest_model()
        start_time = time.perf_counter()
        rf_model.fit(X_train_np, y_train_np)
        rf_train_time = time.perf_counter() - start_time
        
        print("Evaluating Random Forest...")
        start_time = time.perf_counter()
        rf_probs = rf_model.predict_proba(X_test_norm_np)[:, 1]
        rf_inf_time = (time.perf_counter() - start_time) * 1000.0
        rf_preds = (rf_probs >= 0.5).astype(int)
        
        rf_metrics = calculate_metrics(y_test_np, rf_probs, rf_preds, rf_train_time, rf_inf_time)
        raw_results.append({'Scenario': test_scenario, 'Model': 'Random Forest', **rf_metrics})
        vis_data[test_scenario]['preds']['Random Forest'] = (y_test_np, rf_probs, rf_preds)
        
        # --- XGBoost ---
        print("Training XGBoost...")
        xgb_model = get_xgboost_model(y_train_np)
        start_time = time.perf_counter()
        xgb_model.fit(X_train_np, y_train_np)
        xgb_train_time = time.perf_counter() - start_time
        
        print("Evaluating XGBoost...")
        start_time = time.perf_counter()
        xgb_probs = xgb_model.predict_proba(X_test_norm_np)[:, 1]
        xgb_inf_time = (time.perf_counter() - start_time) * 1000.0
        xgb_preds = (xgb_probs >= 0.5).astype(int)
        
        xgb_metrics = calculate_metrics(y_test_np, xgb_probs, xgb_preds, xgb_train_time, xgb_inf_time)
        raw_results.append({'Scenario': test_scenario, 'Model': 'XGBoost', **xgb_metrics})
        vis_data[test_scenario]['preds']['XGBoost'] = (y_test_np, xgb_probs, xgb_preds)
        
        # 3. Train and Evaluate GNNs (GCN and GraphSAGE)
        # Perform 80/20 train/test split within the test scenario graph
        num_nodes = G_test.number_of_nodes()
        indices = np.arange(num_nodes)
        
        # Stratify split if we have enough samples of each class
        classes, counts = np.unique(y_test_np, return_counts=True)
        if len(classes) > 1 and all(c >= 2 for c in counts):
            train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_test_np)
        else:
            train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
            
        train_mask = np.zeros(num_nodes, dtype=bool)
        test_mask = np.zeros(num_nodes, dtype=bool)
        train_mask[train_idx] = True
        test_mask[test_idx] = True
        
        # Prepare PyG Data
        pyg_data = prepare_pyg_data(G_test, X_test_norm, y_test, train_mask, test_mask)
        
        # --- GCN ---
        print("Training GCN...")
        y_true_gcn, y_prob_gcn, y_pred_gcn, gcn_train_t, gcn_inf_t, gcn_embs = train_and_evaluate_gnn(
            'gcn', pyg_data, epochs=100
        )
        gcn_metrics = calculate_metrics(y_true_gcn, y_prob_gcn, y_pred_gcn, gcn_train_t, gcn_inf_t)
        raw_results.append({'Scenario': test_scenario, 'Model': 'GCN', **gcn_metrics})
        vis_data[test_scenario]['preds']['GCN'] = (y_true_gcn, y_prob_gcn, y_pred_gcn)
        vis_data[test_scenario]['gcn_embeddings'] = gcn_embs
        
        # --- GraphSAGE ---
        print("Training GraphSAGE...")
        y_true_sage, y_prob_sage, y_pred_sage, sage_train_t, sage_inf_t, sage_embs = train_and_evaluate_gnn(
            'sage', pyg_data, epochs=100
        )
        sage_metrics = calculate_metrics(y_true_sage, y_prob_sage, y_pred_sage, sage_train_t, sage_inf_t)
        raw_results.append({'Scenario': test_scenario, 'Model': 'GraphSAGE', **sage_metrics})
        vis_data[test_scenario]['preds']['GraphSAGE'] = (y_true_sage, y_prob_sage, y_pred_sage)
        vis_data[test_scenario]['sage_embeddings'] = sage_embs
        
    df_raw_results = pd.DataFrame(raw_results)
    df_raw_results.to_csv(os.path.join(results_dir, 'loso_results.csv'), index=False)
    
    # 4. Generate Summary Table (mean ± std)
    summary_data = []
    models = ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC', 'TrainTime_s', 'InferenceTime_ms']
    
    for model in models:
        model_df = df_raw_results[df_raw_results['Model'] == model]
        model_row = {'Model': model}
        
        for metric in metrics:
            mean_val = model_df[metric].mean()
            std_val = model_df[metric].std()
            
            # Print with appropriate format
            if 'Time' in metric:
                model_row[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
            else:
                model_row[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
                
        summary_data.append(model_row)
        
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(os.path.join(results_dir, 'loso_summary.csv'), index=False)
    
    print("\nSummary results successfully written.")
    return df_raw_results, df_summary, vis_data

def run_botchase_comparison(cache, results_dir):
    """
    Runs BotChase comparison:
    - Train classical models on Scenarios 1-8, 10-13.
    - Test on Scenario 9.
    For GNNs:
      - Evaluate on Scenario 9's 80/20 train/test split (consistent with the transductive setup).
    """
    os.makedirs(results_dir, exist_ok=True)
    raw_results = []
    
    test_scenario = 9
    train_scenarios = [s for s in cache.keys() if s != test_scenario]
    
    print(f"\n==================================================")
    print(f"Running BotChase Comparison (Test on Scenario {test_scenario})")
    print(f"==================================================")
    
    test_data = cache[test_scenario]
    X_test_norm = test_data['norm']
    y_test = test_data['labels']
    
    X_test_norm_np = X_test_norm.values
    y_test_np = y_test.values
    
    # Train classical models on scenarios 1-8, 10-13 combined
    X_train_list = []
    y_train_list = []
    for ts in train_scenarios:
        if ts in cache:
            X_train_list.append(cache[ts]['norm'])
            y_train_list.append(cache[ts]['labels'])
            
    X_train_combined = pd.concat(X_train_list, axis=0)
    y_train_combined = pd.concat(y_train_list, axis=0)
    
    X_train_np = X_train_combined.values
    y_train_np = y_train_combined.values
    
    # --- Random Forest ---
    print("BotChase RF...")
    rf_model = get_random_forest_model()
    start_time = time.perf_counter()
    rf_model.fit(X_train_np, y_train_np)
    rf_train_time = time.perf_counter() - start_time
    
    start_time = time.perf_counter()
    rf_probs = rf_model.predict_proba(X_test_norm_np)[:, 1]
    rf_inf_time = (time.perf_counter() - start_time) * 1000.0
    rf_preds = (rf_probs >= 0.5).astype(int)
    
    rf_metrics = calculate_metrics(y_test_np, rf_probs, rf_preds, rf_train_time, rf_inf_time)
    raw_results.append({'Model': 'Random Forest', **rf_metrics})
    
    # --- XGBoost ---
    print("BotChase XGBoost...")
    xgb_model = get_xgboost_model(y_train_np)
    start_time = time.perf_counter()
    xgb_model.fit(X_train_np, y_train_np)
    xgb_train_time = time.perf_counter() - start_time
    
    start_time = time.perf_counter()
    xgb_probs = xgb_model.predict_proba(X_test_norm_np)[:, 1]
    xgb_inf_time = (time.perf_counter() - start_time) * 1000.0
    xgb_preds = (xgb_probs >= 0.5).astype(int)
    
    xgb_metrics = calculate_metrics(y_test_np, xgb_probs, xgb_preds, xgb_train_time, xgb_inf_time)
    raw_results.append({'Model': 'XGBoost', **xgb_metrics})
    
    # --- GNNs (GCN and GraphSAGE on Scenario 9 transductive split) ---
    G_test = test_data['graph']
    num_nodes = G_test.number_of_nodes()
    indices = np.arange(num_nodes)
    
    classes, counts = np.unique(y_test_np, return_counts=True)
    if len(classes) > 1 and all(c >= 2 for c in counts):
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_test_np)
    else:
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
        
    train_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    
    pyg_data = prepare_pyg_data(G_test, X_test_norm, y_test, train_mask, test_mask)
    
    print("BotChase GCN...")
    y_true_gcn, y_prob_gcn, y_pred_gcn, gcn_train_t, gcn_inf_t, _ = train_and_evaluate_gnn(
        'gcn', pyg_data, epochs=100
    )
    gcn_metrics = calculate_metrics(y_true_gcn, y_prob_gcn, y_pred_gcn, gcn_train_t, gcn_inf_t)
    raw_results.append({'Model': 'GCN', **gcn_metrics})
    
    print("BotChase GraphSAGE...")
    y_true_sage, y_prob_sage, y_pred_sage, sage_train_t, sage_inf_t, _ = train_and_evaluate_gnn(
        'sage', pyg_data, epochs=100
    )
    sage_metrics = calculate_metrics(y_true_sage, y_prob_sage, y_pred_sage, sage_train_t, sage_inf_t)
    raw_results.append({'Model': 'GraphSAGE', **sage_metrics})
    
    df_bc_results = pd.DataFrame(raw_results)
    df_bc_results.to_csv(os.path.join(results_dir, 'botchase_comparison.csv'), index=False)
    print("BotChase comparison results written.")
    return df_bc_results

def calculate_metrics(y_true, y_prob, y_pred, train_time_s, inference_time_ms):
    """
    Helper function to calculate metrics dictionary.
    """
    return {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'Recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'F1': float(f1_score(y_true, y_pred, zero_division=0)),
        'ROC_AUC': float(safe_roc_auc(y_true, y_prob)),
        'PR_AUC': float(safe_pr_auc(y_true, y_prob)),
        'TrainTime_s': float(train_time_s),
        'InferenceTime_ms': float(inference_time_ms)
    }
