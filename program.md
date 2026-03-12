# autoresearch

This project supports two research modes:
1. **GPT language model** — original mode (`train.py`, `prepare.py`)
2. **GNN recommendation system** — new mode (`train_gnn.py`, `prepare_gnn.py`)

> To run GNN experiments, follow the GNN section at the bottom of this file.

---

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!

---

# GNN Recommendation System (LightGCN + PyTorch Geometric)

## Dataset

Retail interaction data from Amazon Reviews 2023 (`All_Beauty` by default).
Prepared once with `uv run prepare_gnn.py`.  Data lives in `~/.cache/autoresearch_gnn/`.

## Setup for GNN experiments

1. **Agree on a run tag** and create branch `autoresearch/<tag>-gnn`.
2. **Prepare data** (once): `uv run prepare_gnn.py`
3. **Read in-scope files**:
   - `prepare_gnn.py` — fixed constants, data loading, evaluation protocol. **Do not modify.**
   - `train_gnn.py` — the file you modify: model, optimizer, hyperparameters, training loop.
4. **Initialize results.tsv** with header row.
5. **Run baseline**: `uv run train_gnn.py > run.log 2>&1`

## GNN Experimentation

**The only file you edit is `train_gnn.py`.**

You CAN change:
- `EMBEDDING_DIM` — user/item embedding size (64 default, try 128, 256)
- `NUM_LAYERS` — LightGCN propagation depth (3 default, try 2, 4)
- `BATCH_SIZE` — samples per step (try 1024, 4096)
- `LR`, `L2_REG` — learning rate and regularisation strength
- `WARMUP_STEPS`, `LR_DECAY` — learning rate schedule
- `EVAL_INTERVAL` — evaluation frequency
- Model architecture: replace LightGCN with NGCF, GraphSAGE, GAT, etc.
- Optimiser: try SGD with momentum, AdamW, or Lion
- Loss function: try softmax loss, WARP loss, margin ranking loss
- Negative sampling: try popularity-biased negatives, hard negatives

You CANNOT:
- Modify `prepare_gnn.py` (fixed data pipeline and constants)
- Change `EVAL_K` or the evaluation protocol
- Install packages not already in `pyproject.toml`

## Goal

**Maximise `val_hr10` (Hit Rate @ 10 on the validation set).**
Higher is better (unlike BPB in the GPT mode where lower is better).

## Output format

```
---
val_hr10:         0.042300
val_ndcg10:       0.021400
val_hr20:         0.067200
val_ndcg20:       0.028900
training_seconds: 300.2
total_seconds:    312.5
peak_vram_mb:     1234.5
num_steps:        4500
num_params:       1,638,400
num_users:        22,363
num_items:        12,101
embedding_dim:    64
num_layers:       3
```

Extract the key metric:
```
grep "^val_hr10:" run.log
```

## GNN results.tsv format

Same 5-column TSV as the GPT mode:
```
commit	val_hr10	memory_gb	status	description
```

- `val_hr10` replaces `val_bpb` as the primary metric (higher = better)
- statuses: `keep`, `discard`, `crash`

## Experiment ideas to try

1. **Larger embeddings**: `EMBEDDING_DIM = 128` or `256` — more capacity
2. **More layers**: `NUM_LAYERS = 4` — deeper propagation
3. **Fewer layers**: `NUM_LAYERS = 2` — less over-smoothing
4. **Higher LR**: `LR = 3e-3` or `5e-3` with warmup
5. **Stronger regularisation**: `L2_REG = 1e-3` — reduce overfitting
6. **Larger batch**: `BATCH_SIZE = 4096` — more stable gradients
7. **Hard negatives**: sample items popular among similar users
8. **Popularity bias correction**: downweight popular items in loss
9. **Softmax loss**: replace BPR with sampled softmax (InfoNCE / contrastive)
10. **NGCF**: add learnable weight matrices to each conv layer
11. **SimGCL**: add graph augmentation and contrastive regularisation
12. **Category-specific tuning**: re-run prepare_gnn.py with a larger category

## The experiment loop

Same as the GPT mode — LOOP FOREVER until manually stopped:

1. Check current git state
2. Modify `train_gnn.py` with a hypothesis
3. `git commit`
4. `uv run train_gnn.py > run.log 2>&1`
5. `grep "^val_hr10:\|^peak_vram_mb:" run.log`
6. Log to results.tsv
7. Keep if `val_hr10` improved; `git reset` otherwise
