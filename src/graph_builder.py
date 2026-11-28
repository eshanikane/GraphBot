import networkx as nx
import pandas as pd
from src.data_loader import is_bot_flow

def build_scenario_graph(df):
    """
    Builds a directed weighted NetworkX DiGraph from the flows dataframe.
    Edge weights are the sum of TotPkts for that direction.
    Nodes are labeled with 'label' = 1 if the IP appeared in a bot flow, else 0.
    """
    # 1. Identify bot IPs
    bot_mask = df['Label'].apply(is_bot_flow)
    bot_ips = set(df.loc[bot_mask, 'SrcAddr'].unique()) | set(df.loc[bot_mask, 'DstAddr'].unique())
    
    # 2. Group flows to aggregate packet counts (optimizes NetworkX insertion speed)
    grouped = df.groupby(['SrcAddr', 'DstAddr', 'Dir'], as_index=False)['TotPkts'].sum()
    
    G = nx.DiGraph()
    
    for _, row in grouped.iterrows():
        src = row['SrcAddr']
        dst = row['DstAddr']
        direction = row['Dir']
        pkts = int(row['TotPkts'])
        
        # Handle directions
        if direction == '->' or direction == '?':
            # Forward flow
            if G.has_edge(src, dst):
                G[src][dst]['weight'] += pkts
            else:
                G.add_edge(src, dst, weight=pkts)
        elif direction == '<-':
            # Reverse flow
            if G.has_edge(dst, src):
                G[dst][src]['weight'] += pkts
            else:
                G.add_edge(dst, src, weight=pkts)
        elif direction == '<->':
            # Bidirectional flow (both directions get the packet count)
            if G.has_edge(src, dst):
                G[src][dst]['weight'] += pkts
            else:
                G.add_edge(src, dst, weight=pkts)
                
            if G.has_edge(dst, src):
                G[dst][src]['weight'] += pkts
            else:
                G.add_edge(dst, src, weight=pkts)
        else:
            # Fallback (treat as forward)
            if G.has_edge(src, dst):
                G[src][dst]['weight'] += pkts
            else:
                G.add_edge(src, dst, weight=pkts)
                
    # 3. Assign node labels
    for node in G.nodes():
        G.nodes[node]['label'] = 1 if node in bot_ips else 0
        
    return G
