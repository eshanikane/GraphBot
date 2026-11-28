import networkx as nx
import pandas as pd

def build_scenario_graph(df):
    """
    Builds a directed weighted NetworkX DiGraph from the flows dataframe.
    Edge weights are the sum of TotPkts for that direction.
    Nodes are labeled with 'label' = 1 if the IP is an infected host (source of a
    From-Botnet flow or destination of a To-Botnet flow), else 0.
    """
    # 1. Identify infected hosts. In CTU-13 the infected host is the SOURCE of a
    #    "From-Botnet" flow and the DESTINATION of a "To-Botnet" flow. The other
    #    endpoint (DNS/web/C&C servers the bot talked to) is NOT labelled as a bot.
    lbl = df['Label'].astype(str).str.lower()
    from_bot = lbl.str.contains('from-botnet', regex=False)
    to_bot = lbl.str.contains('to-botnet', regex=False)
    bot_ips = set(df.loc[from_bot, 'SrcAddr'].unique()) | set(df.loc[to_bot, 'DstAddr'].unique())
    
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
