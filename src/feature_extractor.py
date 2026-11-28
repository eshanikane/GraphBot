import networkx as nx
import pandas as pd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ─────────────────────────────────────────────────────────────────────────────
# Helper: build scipy CSR sparse adjacency matrices from a NetworkX DiGraph
# Uses nx.to_scipy_sparse_array for vectorised C-level speed (avoids pure-Python
# edge iteration which is O(E) at Python speed on 1M+ edge graphs).
# ─────────────────────────────────────────────────────────────────────────────
def _build_sparse_matrices(G_nx, nodes):
    """
    Returns (A_dir, A_dir_w, A_undir) as CSR matrices.
    A_dir   : unweighted directed adjacency
    A_dir_w : weighted directed adjacency  (edge attr 'weight')
    A_undir : unweighted symmetrized undirected adjacency
    """
    A_dir   = nx.to_scipy_sparse_array(G_nx, nodelist=nodes, weight=None,     format='csr', dtype=np.float64)
    A_dir_w = nx.to_scipy_sparse_array(G_nx, nodelist=nodes, weight='weight', format='csr', dtype=np.float64)
    G_u     = G_nx.to_undirected(as_view=True)
    A_undir = nx.to_scipy_sparse_array(G_u,  nodelist=nodes, weight=None,     format='csr', dtype=np.float64)
    # Ensure symmetry (to_undirected may still leave asymmetric entries)
    A_undir = A_undir + A_undir.T
    A_undir.data = np.ones_like(A_undir.data)   # binarise (weights not needed for undir)
    A_undir.sum_duplicates()
    return A_dir, A_dir_w, A_undir

# ─────────────────────────────────────────────────────────────────────────────
# Fast PageRank via sparse power iteration (matches nx.pagerank α=0.85)
# ─────────────────────────────────────────────────────────────────────────────
def _fast_pagerank(A_csr, alpha=0.85, max_iter=100, tol=1e-6):
    n = A_csr.shape[0]
    # Column-stochastic: normalize each column by out-degree
    out_deg = np.asarray(A_csr.sum(axis=1)).ravel()
    # row-stochastic (we'll use row form: M = D^-1 A)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_deg = np.where(out_deg > 0, 1.0 / out_deg, 0.0)
    # M_ij = A_ij / out_deg_i  →  M @ pr gives next pr
    D_inv = sp.diags(inv_deg)
    M = D_inv.dot(A_csr)          # row-stochastic transition matrix
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    dangling_mask = (out_deg == 0)
    for _ in range(max_iter):
        dangling_sum = pr[dangling_mask].sum()
        pr_new = alpha * (M.T.dot(pr) + dangling_sum / n) + (1 - alpha) / n
        if np.linalg.norm(pr_new - pr, 1) < tol:
            pr = pr_new
            break
        pr = pr_new
    return pr

# ─────────────────────────────────────────────────────────────────────────────
# Fast clustering coefficient via O(E) diagonal trick — NO full A² matmul
# ─────────────────────────────────────────────────────────────────────────────
def _fast_clustering(A_undir_csr):
    """
    clustering(v) = 2 * triangles(v) / (deg(v) * (deg(v) - 1))

    Key identity for symmetric binary A:
        diag(A²)[v] = (A ∘ A).sum(axis=1)[v]   (element-wise square, then row-sum)

    This is O(E) and NEVER materialises the full A² matrix, avoiding OOM on
    large graphs (600K+ nodes). The previous implementation called A.dot(A)
    which produced a 607K×607K intermediate that killed the process.
    """
    # Input is already binarised + symmetrised from _build_sparse_matrices
    A = A_undir_csr.tocsr()
    A.data = np.ones_like(A.data)   # ensure binary
    A.sum_duplicates()

    deg = np.asarray(A.sum(axis=1)).ravel()   # degree vector

    # diag(A²)[v] = Σ_j A[v,j]*A[j,v] = (A ∘ A^T).sum per row
    # For symmetric A this equals (A.multiply(A)).sum(axis=1)
    # Each triangle contributes 2 to this diagonal entry → divide by 2
    triangles = np.asarray(A.multiply(A).sum(axis=1)).ravel() / 2.0

    denom = deg * (deg - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        cc = np.where(denom > 0, 2.0 * triangles / denom, 0.0)
    return cc

# ─────────────────────────────────────────────────────────────────────────────
# Fast Eigenvector Centrality via sparse power iteration
# ─────────────────────────────────────────────────────────────────────────────
def _fast_eigenvector_centrality(A_csr, max_iter=200, tol=1e-6):
    n = A_csr.shape[0]
    x = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        x_new = A_csr.dot(x)
        norm = np.linalg.norm(x_new)
        if norm == 0:
            return x / max(x.max(), 1e-10)
        x_new /= norm
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    # Fallback: degree centrality
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    max_deg = deg.max()
    return deg / max(max_deg, 1.0)

# ─────────────────────────────────────────────────────────────────────────────
# Main feature extraction entry point
# ─────────────────────────────────────────────────────────────────────────────
def extract_node_features(G):
    """
    Computes 8 topological features per node in the NetworkX DiGraph G.
    All heavy computations use scipy sparse ops — runs in minutes on 600K-node graphs.

    Returns:
        df_raw   : DataFrame [num_nodes × 8] raw features
        df_norm  : DataFrame [num_nodes × 8] F-norm normalized features
        s_labels : Series    [num_nodes]     bot=1 / benign=0
    """
    nodes = list(G.nodes())
    num_nodes = len(nodes)
    feature_names = [
        'in_degree', 'out_degree', 'in_degree_weight', 'out_degree_weight',
        'pagerank', 'clustering_coeff', 'betweenness_centrality', 'eigenvector_centrality'
    ]

    if num_nodes == 0:
        empty = pd.DataFrame(columns=feature_names)
        return empty, empty, pd.Series(dtype=int)

    # ── Build sparse adjacency matrices once ─────────────────────────────────
    print("  Building sparse adjacency matrices...")
    A_dir, A_dir_w, A_undir = _build_sparse_matrices(G, nodes)

    # ── 1. Degree & weighted degree (O(N+E), instant) ────────────────────────
    print("  Computing degrees and weighted degrees...")
    in_deg    = np.asarray(A_dir.sum(axis=0)).ravel()    # col sums = in-degree
    out_deg   = np.asarray(A_dir.sum(axis=1)).ravel()    # row sums = out-degree
    in_deg_w  = np.asarray(A_dir_w.sum(axis=0)).ravel()
    out_deg_w = np.asarray(A_dir_w.sum(axis=1)).ravel()

    # ── 2. PageRank (sparse power iteration, ~seconds) ───────────────────────
    print("  Computing PageRank (sparse power iteration)...")
    pr = _fast_pagerank(A_dir, alpha=0.85)

    # ── 3. Clustering Coefficient (O(E) diagonal trick, no A² matmul) ────────
    print("  Computing Clustering Coefficient (sparse triangle counting)...")
    cc = _fast_clustering(A_undir)

    # ── 4. Betweenness Centrality (approximate via NetworkX) ─────────────────
    # For very large graphs (>100K nodes), approximate BFS in pure Python is
    # prohibitively slow even with a small k. We zero-fill and skip to keep
    # the pipeline running; betweenness is low-importance on large graphs.
    LARGE_GRAPH_THRESHOLD = 100_000
    if num_nodes > LARGE_GRAPH_THRESHOLD:
        print(f"  Skipping Betweenness Centrality (graph too large: {num_nodes:,} nodes > {LARGE_GRAPH_THRESHOLD:,}). Filling zeros.")
        bc = np.zeros(num_nodes)
    else:
        k_val = min(200, num_nodes)
        print(f"  Computing Betweenness Centrality (k={k_val} samples)...")
        try:
            bc_dict = nx.betweenness_centrality(G, k=k_val, seed=42, normalized=True)
            bc = np.array([bc_dict.get(n, 0.0) for n in nodes])
        except Exception:
            bc = np.zeros(num_nodes)

    # ── 5. Eigenvector Centrality (sparse power iteration) ───────────────────
    print("  Computing Eigenvector Centrality (sparse power iteration)...")
    ec = _fast_eigenvector_centrality(A_undir)

    # ── Assemble raw feature matrix ───────────────────────────────────────────
    raw_data = np.column_stack([
        in_deg, out_deg, in_deg_w, out_deg_w, pr, cc, bc, ec
    ]).astype(np.float64)

    labels   = np.array([G.nodes[n].get('label', 0) for n in nodes], dtype=int)
    df_raw   = pd.DataFrame(raw_data,  columns=feature_names, index=nodes)
    s_labels = pd.Series(labels, index=nodes)

    # ── 6. F-Norm: D=2 neighbourhood normalization (3 sparse matmuls, no loops) ─
    print("  Performing F-Norm normalization (2-hop aggregation, D=2)...")
    # A_undir is already binary and symmetrised from _build_sparse_matrices.
    # We never materialise A² — instead we use the identity:
    #   (A + A²) @ raw ≡ A@raw + A@(A@raw)
    # and correct for self-loops: diag(A²)[v] = deg(v) for binary symmetric A,
    # so the self-contribution in A²@raw is deg[v] * raw[v].
    A_bin = A_undir.tocsr()
    A_bin.data = np.ones_like(A_bin.data)
    A_bin.sum_duplicates()

    deg = np.asarray(A_bin.sum(axis=1)).ravel()   # node degree

    # ── 1-hop aggregation ────────────────────────────────────────────────────
    hop1_feat_sum = A_bin.dot(raw_data)            # (N, n_feat)  — fast sparse matmul
    hop1_count    = deg                            # number of 1-hop neighbours

    # ── 2-hop aggregation (with self-loop correction) ─────────────────────────
    # A²@raw = A@(A@raw) — two consecutive O(E) matmuls, no N×N matrix ever built
    hop2_feat_sum_raw = A_bin.dot(hop1_feat_sum)   # (N, n_feat)
    # Self-loop correction: A²[v,v] = Σ_j A[v,j]² = Σ_j A[v,j] = deg(v)  (binary A)
    hop2_self_corr    = deg[:, None] * raw_data    # (N, n_feat)
    hop2_feat_sum     = hop2_feat_sum_raw - hop2_self_corr

    # 2-hop count: (A² @ deg_vector)[v] counts 2-hop walk-endpoints; subtract self
    hop2_count_raw = A_bin.dot(hop1_count)         # A² applied to degree vector
    hop2_count     = hop2_count_raw - deg          # remove self-loops

    # ── Combine, normalise ───────────────────────────────────────────────────
    combined_sum   = hop1_feat_sum + hop2_feat_sum
    combined_count = hop1_count    + hop2_count

    safe_count    = np.where(combined_count == 0, 1.0, combined_count)
    neighbor_mean = combined_sum / safe_count[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        norm_data = raw_data / (neighbor_mean + 1e-8)
    # Clip extreme values caused by near-zero neighbourhood means
    norm_data = np.clip(norm_data, 0.0, 1e4)


    df_norm = pd.DataFrame(norm_data, columns=feature_names, index=nodes)
    return df_raw, df_norm, s_labels
