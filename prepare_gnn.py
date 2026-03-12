"""
One-time data preparation for GNN recommendation experiments.
Downloads Amazon Reviews 2023 retail dataset and builds a user-item interaction
graph for LightGCN training.

Usage:
    uv run prepare_gnn.py                            # All_Beauty (default)
    uv run prepare_gnn.py --category Toys_and_Games  # different category
    uv run prepare_gnn.py --min-interactions 10       # stricter k-core

Data is cached at ~/.cache/autoresearch_gnn/
"""

import os
import sys
import time
import argparse
from collections import defaultdict

import torch
import numpy as np

# ---------------------------------------------------------------------------
# Constants (fixed — do not modify these in train_gnn.py)
# ---------------------------------------------------------------------------

CACHE_DIR      = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_gnn")
GRAPH_DATA_FILE = os.path.join(CACHE_DIR, "graph_data.pt")

DEFAULT_CATEGORY   = "All_Beauty"   # Amazon Reviews 2023 category
MIN_INTERACTIONS   = 5              # k-core: min interactions per user and item
EVAL_K             = [10, 20]       # top-K cutoffs used in evaluation
EVAL_USERS         = 500            # users sampled per in-training eval (speed)


# ---------------------------------------------------------------------------
# k-core filtering
# ---------------------------------------------------------------------------

def kcore_filter(interactions, k):
    """Iteratively remove users/items with fewer than k interactions."""
    iteration = 0
    while True:
        user_cnt = defaultdict(int)
        item_cnt = defaultdict(int)
        for u, i, _ in interactions:
            user_cnt[u] += 1
            item_cnt[i] += 1
        filtered = [
            (u, i, t) for u, i, t in interactions
            if user_cnt[u] >= k and item_cnt[i] >= k
        ]
        if len(filtered) == len(interactions):
            break
        iteration += 1
        print(f"  k-core iter {iteration}: {len(interactions):,} -> {len(filtered):,}")
        interactions = filtered
    return interactions


# ---------------------------------------------------------------------------
# Download and prepare
# ---------------------------------------------------------------------------

def download_and_prepare(category=DEFAULT_CATEGORY, min_interactions=MIN_INTERACTIONS):
    """Download Amazon Reviews 2023, filter, split, and save graph data."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(GRAPH_DATA_FILE):
        print(f"Graph data already exists at {GRAPH_DATA_FILE}")
        data = torch.load(GRAPH_DATA_FILE, weights_only=False)
        print(f"  Category: {data['category']}  |  "
              f"Users: {data['num_users']:,}  |  Items: {data['num_items']:,}  |  "
              f"Train edges: {len(data['train_edges']):,}")
        return data

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package not installed. Run: uv add datasets")
        sys.exit(1)

    print(f"Downloading Amazon Reviews 2023 — {category} ...")
    t0 = time.time()
    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_review_{category}",
        split="full",
        trust_remote_code=True,
    )
    print(f"  {len(ds):,} reviews loaded in {time.time() - t0:.1f}s")

    # Extract (user, item, timestamp) triples
    print("Extracting interactions...")
    raw = []
    for row in ds:
        u, i, t = row["user_id"], row["asin"], row.get("timestamp") or 0
        if u and i:
            raw.append((u, i, int(t)))

    # Deduplicate: keep most recent per (user, item) pair
    best = {}
    for u, i, t in raw:
        key = (u, i)
        if key not in best or t > best[key][2]:
            best[key] = (u, i, t)
    interactions = list(best.values())
    print(f"  Unique interactions: {len(interactions):,}  (from {len(raw):,} raw reviews)")

    # k-core filtering
    print(f"Applying {min_interactions}-core filter...")
    interactions = kcore_filter(interactions, min_interactions)
    print(f"  Retained {len(interactions):,} interactions")

    # Build contiguous ID mappings
    users = sorted(set(u for u, i, _ in interactions))
    items = sorted(set(i for u, i, _ in interactions))
    user2idx = {u: idx for idx, u in enumerate(users)}
    item2idx = {i: idx for idx, i in enumerate(items)}
    num_users = len(users)
    num_items = len(items)
    density = len(interactions) / (num_users * num_items)
    print(f"  Users: {num_users:,}  Items: {num_items:,}  Density: {density:.4%}")

    # Sort each user's history chronologically
    user_history: dict[int, list[int]] = defaultdict(list)
    for u, i, t in interactions:
        user_history[user2idx[u]].append((item2idx[i], t))
    for uid in user_history:
        user_history[uid].sort(key=lambda x: x[1])

    # Leave-one-out split: last item → test, second-to-last → val, rest → train
    train_edges = []
    val_data:  dict[int, int] = {}
    test_data: dict[int, int] = {}

    for uid, history in user_history.items():
        items_seq = [item for item, _ in history]
        if len(items_seq) < 3:
            # Too short: put everything in train
            train_edges.extend((uid, item) for item in items_seq)
        else:
            test_data[uid] = items_seq[-1]
            val_data[uid]  = items_seq[-2]
            for item in items_seq[:-2]:
                train_edges.append((uid, item))

    train_edges_t = torch.tensor(train_edges, dtype=torch.long)

    # Build per-user positive item sets (train + val + test) for neg sampling
    user_pos_items: dict[int, set] = defaultdict(set)
    for uid, item in train_edges:
        user_pos_items[uid].add(item)
    for uid, item in val_data.items():
        user_pos_items[uid].add(item)
    for uid, item in test_data.items():
        user_pos_items[uid].add(item)

    data = {
        "num_users":     num_users,
        "num_items":     num_items,
        "train_edges":   train_edges_t,          # [N, 2] long tensor
        "val_data":      val_data,               # {user_idx: item_idx}
        "test_data":     test_data,              # {user_idx: item_idx}
        "user_pos_items": dict(user_pos_items),  # {user_idx: set of item_idxs}
        "category":      category,
        "min_interactions": min_interactions,
    }

    torch.save(data, GRAPH_DATA_FILE)
    print(f"\nSaved to {GRAPH_DATA_FILE}")
    return data


# ---------------------------------------------------------------------------
# Runtime loader (called by train_gnn.py)
# ---------------------------------------------------------------------------

def load_graph_data():
    """Load preprocessed graph data. Exits with error if not found."""
    if not os.path.exists(GRAPH_DATA_FILE):
        print(f"ERROR: Graph data not found at {GRAPH_DATA_FILE}")
        print("Run: uv run prepare_gnn.py")
        sys.exit(1)
    return torch.load(GRAPH_DATA_FILE, weights_only=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare retail data for GNN recommendation"
    )
    parser.add_argument(
        "--category", default=DEFAULT_CATEGORY,
        help="Amazon Reviews 2023 category (e.g. All_Beauty, Toys_and_Games)"
    )
    parser.add_argument(
        "--min-interactions", type=int, default=MIN_INTERACTIONS,
        help="Minimum interactions per user/item (k-core)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download and re-process even if cache exists"
    )
    args = parser.parse_args()

    if args.force and os.path.exists(GRAPH_DATA_FILE):
        os.remove(GRAPH_DATA_FILE)
        print("Removed cached graph data (--force)")

    t0 = time.time()
    data = download_and_prepare(args.category, args.min_interactions)
    elapsed = time.time() - t0

    print()
    print("Summary")
    print("-------")
    print(f"  Category:      {data['category']}")
    print(f"  Users:         {data['num_users']:,}")
    print(f"  Items:         {data['num_items']:,}")
    print(f"  Train edges:   {len(data['train_edges']):,}")
    print(f"  Val users:     {len(data['val_data']):,}")
    print(f"  Test users:    {len(data['test_data']):,}")
    print(f"  Prepared in:   {elapsed:.1f}s")
    print()
    print("Ready to train. Run: uv run train_gnn.py")
