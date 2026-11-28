import os
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib
matplotlib.use("Agg")
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc

# Define Color Scheme
COLORS = {
    'bot_node': '#E84040',      # Red
    'benign_node': '#2196F3',   # Blue
    'Random Forest': '#FF9800', # Orange
    'XGBoost': '#9C27B0',       # Purple
    'GCN': '#00BCD4',           # Cyan
    'GraphSAGE': '#4CAF50'      # Green
}

def save_fig(fig, path_prefix):
    """
    Saves the figure at 300 DPI in both PNG and PDF format.
    """
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    fig.savefig(f"{path_prefix}.png", dpi=300, bbox_inches='tight')
    fig.savefig(f"{path_prefix}.pdf", bbox_inches='tight')
    plt.close(fig)

def plot_communication_graph(G, output_prefix):
    """
    Plots a representative communication graph.
    To avoid a massive hairball, we plot all bot nodes and a random sample of benign nodes (up to 150 total nodes).
    """
    np.random.seed(42)
    nodes = list(G.nodes())
    bot_nodes = [n for n in nodes if G.nodes[n].get('label', 0) == 1]
    benign_nodes = [n for n in nodes if G.nodes[n].get('label', 0) == 0]
    
    # Target up to 150 nodes total
    max_benign_sample = max(10, 150 - len(bot_nodes))
    if len(benign_nodes) > max_benign_sample:
        sampled_benign = list(np.random.choice(benign_nodes, max_benign_sample, replace=False))
    else:
        sampled_benign = benign_nodes
        
    sampled_nodes = bot_nodes + sampled_benign
    subgraph = G.subgraph(sampled_nodes)
    
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
    pos = nx.spring_layout(subgraph, k=0.15, seed=42)
    
    # Determine colors for nodes in the subgraph
    node_colors = []
    for node in subgraph.nodes():
        if subgraph.nodes[node].get('label', 0) == 1:
            node_colors.append(COLORS['bot_node'])
        else:
            node_colors.append(COLORS['benign_node'])
            
    # Draw edges with alpha to show overlaps
    nx.draw_networkx_edges(subgraph, pos, ax=ax, alpha=0.15, edge_color='#888888', arrows=True, arrowsize=8)
    # Draw nodes with borders
    nx.draw_networkx_nodes(subgraph, pos, ax=ax, node_color=node_colors, node_size=60, edgecolors='#333333', linewidths=0.5)
    
    ax.set_title("CTU-13 Representative Communication Graph\n(Red = Bots, Blue = Benign)", fontsize=14, fontweight='bold')
    ax.axis('off')
    
    save_fig(fig, output_prefix)

def plot_feature_importance(rf_importances, xgb_importances, feature_names, output_prefix):
    """
    Plots feature importance bar chart for RF vs XGBoost side by side.
    """
    x = np.arange(len(feature_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Side by side bars
    rects1 = ax.bar(x - width/2, rf_importances, width, label='Random Forest', color=COLORS['Random Forest'])
    rects2 = ax.bar(x + width/2, xgb_importances, width, label='XGBoost', color=COLORS['XGBoost'])
    
    ax.set_ylabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance Comparison (RF vs XGBoost)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=30, ha='right', fontsize=10)
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    
    sns.despine()
    plt.tight_layout()
    
    save_fig(fig, output_prefix)

def plot_confusion_matrices(y_trues, y_preds, models, output_prefix):
    """
    Plots confusion matrices for all 4 models in a 2x2 grid.
    y_trues: dict mapping model name to y_true array.
    y_preds: dict mapping model name to y_pred array.
    models: list of model name strings.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        if model in y_trues and model in y_preds:
            cm = confusion_matrix(y_trues[model], y_preds[model])
            # If confusion matrix is 1x1, format it to 2x2
            if cm.shape == (1, 1):
                temp = np.zeros((2, 2), dtype=int)
                # Map based on class present
                cls = y_trues[model][0]
                temp[cls, cls] = cm[0, 0]
                cm = temp
                
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                        annot_kws={'size': 14, 'weight': 'bold'})
            ax.set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
            ax.set_ylabel('True Label', fontsize=11, fontweight='bold')
            ax.set_xticklabels(['Benign', 'Bot'])
            ax.set_yticklabels(['Benign', 'Bot'])
            ax.set_title(model, fontsize=12, fontweight='bold', color=COLORS[model])
        else:
            ax.text(0.5, 0.5, f"No Data for {model}", ha='center', va='center')
            ax.axis('off')
            
    fig.suptitle('Confusion Matrices comparison', fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    save_fig(fig, output_prefix)

def plot_roc_curves(y_trues, y_probs, models, output_prefix):
    """
    Plots ROC curves for all 4 models on a single plot.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for model in models:
        if model in y_trues and model in y_probs:
            y_t = y_trues[model]
            y_p = y_probs[model]
            
            if len(np.unique(y_t)) < 2:
                continue
                
            fpr, tpr, _ = roc_curve(y_t, y_p)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=COLORS[model], lw=2, label=f'{model} (AUC = {roc_auc:.4f})')
            
    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', alpha=0.7)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", frameon=True)
    sns.despine()
    
    save_fig(fig, output_prefix)

def plot_pr_curves(y_trues, y_probs, models, output_prefix):
    """
    Plots Precision-Recall curves for all 4 models on a single plot.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for model in models:
        if model in y_trues and model in y_probs:
            y_t = y_trues[model]
            y_p = y_probs[model]
            
            precision, recall, _ = precision_recall_curve(y_t, y_p)
            pr_auc = auc(recall, precision)
            ax.plot(recall, precision, color=COLORS[model], lw=2, label=f'{model} (PR AUC = {pr_auc:.4f})')
            
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    ax.legend(loc="lower left", frameon=True)
    sns.despine()
    
    save_fig(fig, output_prefix)

def plot_tsne(df_features, gnn_embeddings, labels, output_prefix):
    """
    Plots t-SNE projection of raw features vs GNN embeddings side by side.
    """
    # Sample nodes to keep t-SNE execution time low and plot clean (up to 1200 nodes)
    np.random.seed(42)
    num_nodes = len(labels)
    
    # We want to keep ALL bots in our sample to ensure they are visible, then sample benigns
    bot_idx = np.where(labels == 1)[0]
    benign_idx = np.where(labels == 0)[0]
    
    max_benign_sample = max(100, 1000 - len(bot_idx))
    if len(benign_idx) > max_benign_sample:
        sampled_benign = np.random.choice(benign_idx, max_benign_sample, replace=False)
    else:
        sampled_benign = benign_idx
        
    sampled_indices = np.concatenate([bot_idx, sampled_benign])
    np.random.shuffle(sampled_indices) # Shuffle to mix bot and benign in drawing order
    
    # Slicing
    X_raw_sampled = df_features.values[sampled_indices]
    X_gnn_sampled = gnn_embeddings[sampled_indices]
    y_sampled = labels.values[sampled_indices]
    
    # t-SNE on raw features
    print("Computing t-SNE on raw features...")
    tsne_raw = TSNE(n_components=2, random_state=42, n_iter=1000)
    raw_2d = tsne_raw.fit_transform(X_raw_sampled)
    
    # t-SNE on GNN embeddings
    print("Computing t-SNE on GNN embeddings...")
    tsne_gnn = TSNE(n_components=2, random_state=42, n_iter=1000)
    gnn_2d = tsne_gnn.fit_transform(X_gnn_sampled)
    
    # Mapping colors
    colors_sampled = [COLORS['bot_node'] if label == 1 else COLORS['benign_node'] for label in y_sampled]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Raw features t-SNE plot
    axes[0].scatter(raw_2d[:, 0], raw_2d[:, 1], c=colors_sampled, alpha=0.7, edgecolors='k', linewidths=0.2, s=30)
    axes[0].set_title('t-SNE on Normalized Raw Features', fontsize=13, fontweight='bold')
    axes[0].axis('off')
    
    # GNN embeddings t-SNE plot
    scatter = axes[1].scatter(gnn_2d[:, 0], gnn_2d[:, 1], c=colors_sampled, alpha=0.7, edgecolors='k', linewidths=0.2, s=30)
    axes[1].set_title('t-SNE on GNN Embeddings', fontsize=13, fontweight='bold')
    axes[1].axis('off')
    
    # Add manual legend
    # pyrefly: ignore [missing-import]
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Benign Node', markerfacecolor=COLORS['benign_node'], markersize=10, markeredgecolor='k', markeredgewidth=0.5),
        Line2D([0], [0], marker='o', color='w', label='Bot Node', markerfacecolor=COLORS['bot_node'], markersize=10, markeredgecolor='k', markeredgewidth=0.5)
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, frameon=True, facecolor='white', edgecolor='none')
    
    fig.suptitle('t-SNE Projections: Raw Features vs GNN Representations', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    
    save_fig(fig, output_prefix)

def plot_loso_heatmap(df_results, output_prefix):
    """
    Plots a heatmap showing the LOSO F1 score per scenario and model.
    """
    # Pivot results to get Scenario as index and Model as columns
    pivot_df = df_results.pivot(index='Scenario', columns='Model', values='F1')
    
    # Ensure all models are present and in the correct order
    models_order = ['Random Forest', 'XGBoost', 'GCN', 'GraphSAGE']
    pivot_df = pivot_df.reindex(columns=models_order)
    
    # Ensure scenarios are ordered 1 to 13
    pivot_df = pivot_df.sort_index()
    
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(pivot_df, annot=True, fmt='.4f', cmap='viridis', cbar=True, ax=ax,
                linewidths=0.5, annot_kws={'size': 11, 'weight': 'bold'})
    
    ax.set_title('LOSO cross-validation F1-Score Heatmap', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('CTU-13 Scenario', fontsize=12, fontweight='bold')
    ax.set_xlabel('Detection Model', fontsize=12, fontweight='bold')
    ax.set_yticklabels([f"Scenario {i}" for i in pivot_df.index], rotation=0)
    
    plt.tight_layout()
    
    save_fig(fig, output_prefix)
