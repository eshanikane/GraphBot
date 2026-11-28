"""
Generates a 13-panel communication graph figure for all CTU-13 scenarios.
Loads directly from the feature cache — no re-processing needed.
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

CACHE_PATH = './results/feature_cache_v2.pkl'
OUTPUT_PREFIX = './results/figures/all_comm_graphs'

BOT_COLOR    = '#E84040'
BENIGN_COLOR = '#2196F3'

def plot_single_scenario(ax, G, scenario_id):
    np.random.seed(42)
    nodes = list(G.nodes())
    bot_nodes    = [n for n in nodes if G.nodes[n].get('label', 0) == 1]
    benign_nodes = [n for n in nodes if G.nodes[n].get('label', 0) == 0]

    # Sample up to 200 nodes total — keep all bots, sample benign
    max_benign = max(10, 200 - len(bot_nodes))
    if len(benign_nodes) > max_benign:
        sampled_benign = list(np.random.choice(benign_nodes, max_benign, replace=False))
    else:
        sampled_benign = benign_nodes

    sampled_nodes = bot_nodes + sampled_benign
    subgraph = G.subgraph(sampled_nodes)

    pos = nx.spring_layout(subgraph, k=0.3, seed=42)

    node_colors = [
        BOT_COLOR if subgraph.nodes[n].get('label', 0) == 1 else BENIGN_COLOR
        for n in subgraph.nodes()
    ]

    nx.draw_networkx_edges(subgraph, pos, ax=ax, alpha=0.12,
                           edge_color='#888888', arrows=False)
    nx.draw_networkx_nodes(subgraph, pos, ax=ax,
                           node_color=node_colors, node_size=25,
                           edgecolors='#222222', linewidths=0.3)

    n_bots   = len(bot_nodes)
    n_benign = len(benign_nodes)
    n_edges  = G.number_of_edges()
    ax.set_title(
        f"Scenario {scenario_id}\n"
        f"{G.number_of_nodes():,} nodes | {n_edges:,} edges\n"
        f"Bots: {n_bots} | Benign: {n_benign}",
        fontsize=7, fontweight='bold', pad=4
    )
    ax.axis('off')


def main():
    print(f"Loading cache from {CACHE_PATH}...")
    with open(CACHE_PATH, 'rb') as f:
        cache = pickle.load(f)
    print(f"Loaded {len(cache)} scenarios.")

    scenarios = sorted(cache.keys())  # 1..13

    # 4 columns × 4 rows grid (last cell blank for 13 scenarios)
    ncols = 4
    nrows = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 20),
                             facecolor='white')
    axes_flat = axes.flatten()

    for i, scenario_id in enumerate(scenarios):
        print(f"  Plotting Scenario {scenario_id}...")
        G = cache[scenario_id]['graph']
        plot_single_scenario(axes_flat[i], G, scenario_id)

    # Hide unused subplots (slot 13 in a 4×4 = index 13 and 14, 15)
    for j in range(len(scenarios), len(axes_flat)):
        axes_flat[j].axis('off')

    # Legend
    bot_patch    = mpatches.Patch(color=BOT_COLOR,    label='Bot Node')
    benign_patch = mpatches.Patch(color=BENIGN_COLOR, label='Benign Node')
    fig.legend(handles=[bot_patch, benign_patch],
               loc='lower right', fontsize=14,
               frameon=True, facecolor='white', edgecolor='grey',
               ncol=2, bbox_to_anchor=(0.98, 0.01))

    fig.suptitle(
        'CTU-13 Communication Graphs — All 13 Scenarios\n'
        '(Sampled subgraph: all bots + up to 190 benign nodes per scenario)',
        fontsize=16, fontweight='bold', y=1.01
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(OUTPUT_PREFIX), exist_ok=True)
    fig.savefig(f"{OUTPUT_PREFIX}.png", dpi=200, bbox_inches='tight')
    fig.savefig(f"{OUTPUT_PREFIX}.pdf", bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved to {OUTPUT_PREFIX}.png / .pdf")


if __name__ == '__main__':
    main()
