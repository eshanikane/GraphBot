import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.data import Data
from sklearn.preprocessing import MinMaxScaler

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_dim=64, num_classes=2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x
        
    def get_embeddings(self, x, edge_index):
        # Return the 64-dimensional activations from the first layer
        self.eval()
        with torch.no_grad():
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            return x

class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_dim=64, num_classes=2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x
        
    def get_embeddings(self, x, edge_index):
        self.eval()
        with torch.no_grad():
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            return x

def get_device(num_nodes=0):
    """
    Detects hardware: MPS (Apple Silicon M2) > CUDA > CPU.
    Falls back to CPU for large graphs (>50K nodes) where MPS
    is known to deadlock silently during GCN message passing.
    """
    # MPS deadlocks on very large graphs — use CPU for safety above 200K nodes
    if num_nodes > 200_000:
        print(f"  [Device] Graph has {num_nodes:,} nodes — using CPU to avoid MPS deadlock.")
        return torch.device('cpu')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

def prepare_pyg_data(G, df_features, labels, train_mask, test_mask):
    """
    MinMax normalizes features and constructs PyTorch Geometric Data object.
    Scales features using only training nodes to avoid data leakage.
    """
    # MinMax Scale features
    scaler = MinMaxScaler()
    features_arr = df_features.values
    
    # Fit scaler using only train mask indices
    train_indices = np.where(train_mask)[0]
    if len(train_indices) > 0:
        scaler.fit(features_arr[train_indices])
    else:
        scaler.fit(features_arr)
        
    features_scaled = scaler.transform(features_arr)
    
    x = torch.tensor(features_scaled, dtype=torch.float)
    y = torch.tensor(labels.values, dtype=torch.long)
    
    # COO formatting for edge index — vectorized via numpy (much faster than Python loops)
    nodes = list(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    
    edges = list(G.edges())
    if len(edges) > 0:
        edges_np = np.array([(node_to_idx[u], node_to_idx[v]) for u, v in edges], dtype=np.int64)
        edge_index = torch.tensor(edges_np.T, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=torch.tensor(train_mask, dtype=torch.bool),
        test_mask=torch.tensor(test_mask, dtype=torch.bool)
    )
    
    return data

def train_and_evaluate_gnn(model_type, data, epochs=100, lr=0.01, weight_decay=5e-4):
    """
    Trains and evaluates a GNN (GCN or GraphSAGE) using the provided PyG Data.
    Returns:
        y_true_test: numpy array of true labels for test set.
        y_prob_test: numpy array of predicted probabilities of positive class for test set.
        y_pred_test: numpy array of predicted classes for test set.
        train_time_s: float training time in seconds.
        inference_time_ms: float inference time in milliseconds on the test set.
        embeddings: numpy array of shape [num_nodes, hidden_dim] containing GNN node representations.
    """
    num_nodes = data.x.shape[0]
    device = get_device(num_nodes)
    
    # Initialize model
    in_channels = data.x.shape[1]
    if model_type.lower() == 'gcn':
        model = GCN(in_channels).to(device)
    else:
        model = GraphSAGE(in_channels).to(device)
        
    # Copy data to device
    data = data.to(device)
    
    # Compute class weights for imbalanced loss
    y_train = data.y[data.train_mask]
    num_benign = (y_train == 0).sum().item()
    num_bot = (y_train == 1).sum().item()
    total = max(num_benign + num_bot, 1)
    
    w_benign = total / (2.0 * max(num_benign, 1))
    w_bot = total / (2.0 * max(num_bot, 1))
    
    weights = torch.tensor([w_benign, w_bot], dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Train GNN
    model.train()
    start_train = time.perf_counter()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
    train_time_s = time.perf_counter() - start_train
    
    # Evaluate GNN
    model.eval()
    with torch.no_grad():
        start_inf = time.perf_counter()
        out = model(data.x, data.edge_index)
        # Standardize timing specifically for the test set predictions
        _ = out[data.test_mask]
        inference_time_ms = (time.perf_counter() - start_inf) * 1000.0
        
        # Softmax to get probabilities
        probs = F.softmax(out, dim=1)
        
        y_prob_test = probs[data.test_mask, 1].cpu().numpy()
        y_pred_test = (y_prob_test >= 0.5).astype(int)
        y_true_test = data.y[data.test_mask].cpu().numpy()
        
        # Extract GNN node representations
        emb = model.get_embeddings(data.x, data.edge_index)
        embeddings = emb.cpu().numpy()
        
    return y_true_test, y_prob_test, y_pred_test, train_time_s, inference_time_ms, embeddings


def prepare_pyg_graph(G, df_features, labels, scaler, edge_index=None):
    """
    Builds a PyG Data object for one whole scenario graph, scaling features with a
    scaler that was fitted on the TRAINING scenarios only (no test leakage).
    """
    x = torch.tensor(scaler.transform(df_features.values), dtype=torch.float)
    y = torch.tensor(labels.values, dtype=torch.long)
    if edge_index is None:
        node_to_idx = {node: idx for idx, node in enumerate(G.nodes())}
        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()]
        if edges:
            edge_index = torch.tensor(np.array(edges, dtype=np.int64).T, dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def train_and_evaluate_gnn_loso(model_type, train_graphs, test_graph, epochs=100, lr=0.01, weight_decay=5e-4):
    """
    Cross-scenario (inductive) GNN evaluation, matching the protocol used for the
    classical models: train on the graphs of the training scenarios, then predict
    every node of the unseen test scenario graph.

    train_graphs: list of PyG Data (whole scenario graphs, with x, edge_index, y)
    test_graph:   PyG Data for the held-out scenario
    Returns the same tuple as train_and_evaluate_gnn (test set = all test-graph nodes).
    """
    max_nodes = max([g.x.shape[0] for g in train_graphs] + [test_graph.x.shape[0]])
    device = get_device(max_nodes)
    in_channels = test_graph.x.shape[1]
    model = (GCN(in_channels) if model_type.lower() == 'gcn' else GraphSAGE(in_channels)).to(device)

    y_all = torch.cat([g.y for g in train_graphs])
    num_benign = int((y_all == 0).sum())
    num_bot = int((y_all == 1).sum())
    total = max(num_benign + num_bot, 1)
    weights = torch.tensor([total / (2.0 * max(num_benign, 1)), total / (2.0 * max(num_bot, 1))],
                           dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    start_train = time.perf_counter()
    for _ in range(epochs):
        for g in train_graphs:
            g = g.to(device)
            optimizer.zero_grad()
            loss = criterion(model(g.x, g.edge_index), g.y)
            loss.backward()
            optimizer.step()
    train_time_s = time.perf_counter() - start_train

    model.eval()
    tg = test_graph.to(device)
    with torch.no_grad():
        start_inf = time.perf_counter()
        out = model(tg.x, tg.edge_index)
        if device.type != 'cpu':
            getattr(torch, device.type).synchronize()
        inference_time_ms = (time.perf_counter() - start_inf) * 1000.0
        y_prob = F.softmax(out, dim=1)[:, 1].cpu().numpy()
        y_pred = (y_prob >= 0.5).astype(int)
        y_true = tg.y.cpu().numpy()
        embeddings = model.get_embeddings(tg.x, tg.edge_index).cpu().numpy()
    return y_true, y_prob, y_pred, train_time_s, inference_time_ms, embeddings
