"""
GNN recommendation system using LightGCN + PyTorch Geometric.
Trained on retail data (Amazon Reviews) with BPR loss.

Usage: uv run train_gnn.py

Reference: He et al., "LightGCN: Simplifying and Powering Graph Convolution
Network for Recommendation", SIGIR 2020. https://arxiv.org/abs/2002.02126
"""

import gc
import math
import time
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import LGConv
from torch_geometric.utils import degree

from prepare_gnn import (
    load_graph_data,
    EVAL_K,
    EVAL_USERS,
    MIN_INTERACTIONS,
)

# ---------------------------------------------------------------------------
# Hyperparameters  (edit these — everything below is fair game)
# ---------------------------------------------------------------------------

# Model architecture
EMBEDDING_DIM  = 64    # user and item embedding dimension
NUM_LAYERS     = 3     # LightGCN propagation depth

# Optimization
LR             = 1e-3  # Adam learning rate
L2_REG         = 1e-4  # L2 regularisation on embeddings (BPR loss term)
BATCH_SIZE     = 2048  # (user, pos_item, neg_item) triples per step

# Training schedule
WARMUP_STEPS   = 200   # linear LR warmup
LR_DECAY       = True  # cosine decay after warmup

# Evaluation
EVAL_INTERVAL  = 100   # steps between in-training eval snapshots

# Time budget (fixed — do not change)
TIME_BUDGET    = 300   # seconds (5 minutes)

# ---------------------------------------------------------------------------
# LightGCN model
# ---------------------------------------------------------------------------

@dataclass
class LightGCNConfig:
    num_users:     int
    num_items:     int
    embedding_dim: int = 64
    num_layers:    int = 3


class LightGCN(nn.Module):
    """
    LightGCN recommendation model.

    Architecture:
      - One embedding table each for users and items (no feature transforms).
      - K rounds of graph convolution on the bipartite user-item graph.
        Each LGConv layer is simply: x_new = A_hat @ x  (no parameters).
      - Final embedding = mean over layers 0..K.
      - Trained with BPR (pairwise ranking) loss + L2 regularisation.
    """

    def __init__(self, config: LightGCNConfig):
        super().__init__()
        self.config    = config
        self.num_users = config.num_users
        self.num_items = config.num_items

        self.user_embedding = nn.Embedding(config.num_users, config.embedding_dim)
        self.item_embedding = nn.Embedding(config.num_items, config.embedding_dim)

        # LGConv has no learnable parameters — it is pure neighbourhood aggregation
        # normalize=False because we pre-compute symmetric-normalised edge weights
        self.convs = nn.ModuleList(
            [LGConv(normalize=False) for _ in range(config.num_layers)]
        )

        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    # ------------------------------------------------------------------
    def get_embeddings(self, edge_index, edge_weight):
        """
        Run LightGCN propagation and return (user_emb, item_emb).
        Both tensors have shape [N, embedding_dim].
        """
        # Stack user + item embeddings into a single [num_nodes, dim] matrix
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)

        # Multi-hop propagation
        all_layers = [x]
        for conv in self.convs:
            x = conv(x, edge_index, edge_weight)
            all_layers.append(x)

        # Layer combination: mean pooling (LightGCN paper, eq. 11)
        final = torch.stack(all_layers, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]

    # ------------------------------------------------------------------
    def forward(self, edge_index, edge_weight, users, pos_items, neg_items):
        user_emb, item_emb = self.get_embeddings(edge_index, edge_weight)
        return user_emb[users], item_emb[pos_items], item_emb[neg_items]

    # ------------------------------------------------------------------
    def bpr_loss(self, u, pos, neg, l2_reg=1e-4):
        """
        Bayesian Personalised Ranking loss (Rendle et al., 2009).
        Maximises the score gap between observed and unobserved interactions.
        """
        pos_scores = (u * pos).sum(dim=-1)
        neg_scores = (u * neg).sum(dim=-1)
        bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

        # L2 regularisation only on the batch embeddings (efficient)
        reg = (
            u.norm(2).pow(2) + pos.norm(2).pow(2) + neg.norm(2).pow(2)
        ) / u.size(0)
        return bpr + l2_reg * reg

    # ------------------------------------------------------------------
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------------

def build_norm_adj(train_edges: torch.Tensor, num_users: int, num_items: int, device):
    """
    Build the symmetric-normalised bipartite adjacency for LightGCN.

    The bipartite graph has num_users + num_items nodes.
    User node u and item node (num_users + i) are connected for each
    training interaction (u, i).  The graph is made undirected.

    Normalisation: A_hat = D^{-1/2} A D^{-1/2}
    """
    num_nodes = num_users + num_items

    row = train_edges[:, 0]              # user indices   [0, num_users)
    col = train_edges[:, 1] + num_users  # item indices   [num_users, num_nodes)

    # Undirected: add both (user→item) and (item→user) edges
    edge_index = torch.cat(
        [torch.stack([row, col], dim=0),
         torch.stack([col, row], dim=0)],
        dim=1,
    ).to(device)

    # Degree-based symmetric normalisation
    deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float32)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    edge_weight = deg_inv_sqrt[edge_index[0]] * deg_inv_sqrt[edge_index[1]]

    return edge_index, edge_weight


# ---------------------------------------------------------------------------
# Batch sampling
# ---------------------------------------------------------------------------

def sample_batch(train_edges_np, num_items, batch_size, device):
    """
    Sample (user, pos_item, neg_item) triples for BPR training.

    Uses numpy for fast random indexing.  Negative items are sampled
    uniformly at random; occasional false negatives are negligible given
    the low interaction density of typical retail datasets.
    """
    idx = np.random.randint(0, len(train_edges_np), batch_size)
    users     = train_edges_np[idx, 0]
    pos_items = train_edges_np[idx, 1]
    neg_items = np.random.randint(0, num_items, batch_size)

    return (
        torch.from_numpy(users.copy()).long().to(device),
        torch.from_numpy(pos_items.copy()).long().to(device),
        torch.from_numpy(neg_items.copy()).long().to(device),
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, edge_index, edge_weight, eval_data, user_pos_items,
             num_items, k_list, max_users=None):
    """
    Compute HR@K and NDCG@K on eval_data = {user_idx: ground_truth_item}.

    For speed, evaluation is batched over users and optionally limited to
    max_users random users.  Items already interacted with are NOT masked
    out here (standard LightGCN paper protocol for leave-one-out eval).
    """
    model.eval()
    user_emb, item_emb = model.get_embeddings(edge_index, edge_weight)

    all_users = list(eval_data.keys())
    if max_users and len(all_users) > max_users:
        all_users = random.sample(all_users, max_users)

    max_k = max(k_list)
    hr    = {k: [] for k in k_list}
    ndcg  = {k: [] for k in k_list}

    batch_sz = 256
    for start in range(0, len(all_users), batch_sz):
        batch_users = all_users[start : start + batch_sz]
        u_emb  = user_emb[batch_users]               # [B, dim]
        scores = torch.mm(u_emb, item_emb.t())        # [B, num_items]

        # Get top-max_k item indices per user
        _, top_items = torch.topk(scores, max_k, dim=1)  # [B, max_k]
        top_items = top_items.cpu().tolist()

        for i, user in enumerate(batch_users):
            gt = eval_data[user]
            top = top_items[i]
            for k in k_list:
                top_k = top[:k]
                if gt in top_k:
                    hr[k].append(1.0)
                    rank = top_k.index(gt) + 1
                    ndcg[k].append(1.0 / math.log2(rank + 1))
                else:
                    hr[k].append(0.0)
                    ndcg[k].append(0.0)

    model.train()
    return (
        {k: float(np.mean(hr[k]))   for k in k_list},
        {k: float(np.mean(ndcg[k])) for k in k_list},
    )


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load data
print("Loading graph data...")
data          = load_graph_data()
num_users     = data["num_users"]
num_items     = data["num_items"]
train_edges   = data["train_edges"]          # [N, 2] long tensor
val_data      = data["val_data"]             # {user_idx: item_idx}
test_data     = data["test_data"]            # {user_idx: item_idx}
user_pos_items = data["user_pos_items"]      # {user_idx: set}

print(f"Category:        {data['category']}")
print(f"Users:           {num_users:,}")
print(f"Items:           {num_items:,}")
print(f"Train edges:     {len(train_edges):,}")
print(f"Val / Test users: {len(val_data):,} / {len(test_data):,}")

# Build normalised adjacency matrix (stays on GPU for the full run)
print("Building normalised adjacency matrix...")
edge_index, edge_weight = build_norm_adj(train_edges, num_users, num_items, device)
print(f"Graph edges (bidirectional): {edge_index.size(1):,}")

# Numpy copy of train edges for fast batch sampling
train_edges_np = train_edges.numpy()

# Build model
config = LightGCNConfig(
    num_users=num_users,
    num_items=num_items,
    embedding_dim=EMBEDDING_DIM,
    num_layers=NUM_LAYERS,
)
model = LightGCN(config).to(device)
print(f"Model params:    {model.num_params():,}")
print(f"Config:          {asdict(config)}")

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print(f"\nTime budget: {TIME_BUDGET}s")
print(f"Batch size:  {BATCH_SIZE}")

# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr(step, total_training_time):
    """Linear warmup then cosine decay."""
    if not LR_DECAY:
        return LR
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    # Cosine decay based on wall-clock progress
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    return LR * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
total_training_time = 0.0
step   = 0
smooth_loss = 0.0

# Track best metrics seen so far (for final reporting)
best_hr10   = 0.0
best_ndcg10 = 0.0

while True:
    t0 = time.time()

    users, pos_items, neg_items = sample_batch(
        train_edges_np, num_items, BATCH_SIZE, device
    )

    optimizer.zero_grad()
    u, pos, neg = model(edge_index, edge_weight, users, pos_items, neg_items)
    loss = model.bpr_loss(u, pos, neg, l2_reg=L2_REG)
    loss.backward()

    # Update LR
    for pg in optimizer.param_groups:
        pg["lr"] = get_lr(step, total_training_time)
    optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0

    if step > 5:  # skip first steps (torch JIT warmup)
        total_training_time += dt

    # Smooth loss tracking
    ema = 0.95
    smooth_loss = ema * smooth_loss + (1 - ema) * loss.item()
    debiased    = smooth_loss / (1 - ema ** (step + 1))

    progress  = min(total_training_time / TIME_BUDGET, 1.0)
    remaining = max(0.0, TIME_BUDGET - total_training_time)

    # Periodic in-training evaluation (sampled for speed)
    if step > 0 and step % EVAL_INTERVAL == 0:
        hr, ndcg = evaluate(
            model, edge_index, edge_weight, val_data, user_pos_items,
            num_items, EVAL_K, max_users=EVAL_USERS,
        )
        best_hr10   = max(best_hr10,   hr[10])
        best_ndcg10 = max(best_ndcg10, ndcg[10])
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"\nstep {step:05d} ({100*progress:.1f}%) | "
            f"loss: {debiased:.4f} | lr: {lr_now:.2e} | "
            f"HR@10: {hr[10]:.4f} | NDCG@10: {ndcg[10]:.4f} | "
            f"HR@20: {hr[20]:.4f} | NDCG@20: {ndcg[20]:.4f} | "
            f"remaining: {remaining:.0f}s"
        )
    else:
        print(
            f"\rstep {step:05d} ({100*progress:.1f}%) | "
            f"loss: {debiased:.4f} | remaining: {remaining:.0f}s    ",
            end="", flush=True,
        )

    # GC management (freeze after first step to avoid GC stalls)
    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()

    step += 1

    if step > 5 and total_training_time >= TIME_BUDGET:
        break

print()  # newline after \r log

# ---------------------------------------------------------------------------
# Final evaluation (full val set, no user limit)
# ---------------------------------------------------------------------------

print("Running final evaluation on full validation set...")
model.eval()
hr_val, ndcg_val = evaluate(
    model, edge_index, edge_weight, val_data, user_pos_items,
    num_items, EVAL_K, max_users=None,
)

# ---------------------------------------------------------------------------
# Summary output  (grep-friendly format matching the original project)
# ---------------------------------------------------------------------------

t_end = time.time()
peak_vram_mb = (
    torch.cuda.max_memory_allocated() / 1024 / 1024
    if device.type == "cuda" else 0.0
)

print("---")
print(f"val_hr10:         {hr_val[10]:.6f}")
print(f"val_ndcg10:       {ndcg_val[10]:.6f}")
print(f"val_hr20:         {hr_val[20]:.6f}")
print(f"val_ndcg20:       {ndcg_val[20]:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_steps:        {step}")
print(f"num_params:       {model.num_params():,}")
print(f"num_users:        {num_users:,}")
print(f"num_items:        {num_items:,}")
print(f"embedding_dim:    {EMBEDDING_DIM}")
print(f"num_layers:       {NUM_LAYERS}")
