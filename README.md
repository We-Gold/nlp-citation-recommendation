# nlp-citation-recommendation
Citation recommendation based on the OpenAlex graph dataset, focused on Sociology and Political Science.

## Turing setup

```bash
make turing-setup
make turing-setup SLURM=1 # Definitely do it this way 
```

Installs [uv](https://docs.astral.sh/uv/) if it's missing, downloads and unzips the processed data from Google Drive into `data/processed/`, runs `uv sync`, then builds the preprocess, BM25 and SPECTER2 steps. Logs go to `logs/` (`data.log`, `turing-setup.log`), and rerunning resumes where it stopped.

## Walk baseline

```bash
make walk-eval SLURM=1
```

Builds the heterogeneous graph (works linked by citations, related works, authors, institutions, venues, topics, keywords and funders) as CSR arrays under `graph/`. It then scores the cosine-similarity-weighted random walks against the other methods in `evaluation.methods`, writing the results to `baseline_eval/summary.csv`. Neither step needs a GPU, so both jobs request CPU only with 64 GB of memory. Walk settings live in `[walk]` and `[walk.relations]` in `configs/pipeline.toml`.

## Methods

| Method | What it does | Settings |
|---|---|---|
| `most_cited` | Most-cited earlier works, counting only citations made before the query | none |
| `bm25`, `specter2`, `rrf` | Keyword search, embedding search, and their fusion | `[bm25]`, `[specter2]`, `[rrf]` |
| `seed_refs` | Each RRF seed votes for itself and the works it cites | `[seed_refs]` |
| `walk` | Cosine-similarity-weighted random walks from the RRF seeds | `[walk]`, `[walk.relations]` |

## Query sets

Evaluation papers come from one shuffled order per year, split into `test` (20 per year, the reported numbers), `tune` (20 per year, for choosing settings) and `train` (100 per year, for learned models). The sets never overlap. Add `SPLIT=tune` or `SPLIT=train` to any evaluation target to run on another set. Its outputs go to `<step>-<split>/` and its log to `logs/<step>-<split>.log`; test keeps the plain names.

Choose settings on `tune` only, and run `test` once settings are fixed, so the reported numbers aren't tuned to the test papers.

## Tuning a method

Each sweep scores a method's current settings (`base`) and every variant listed in `configs/pipeline.toml` on one query set:

```bash
make seed_refs_sweep SPLIT=tune SLURM=1    # [[seed_refs_sweep.variants]]
make walk_sweep SPLIT=tune SLURM=1         # [[walk_sweep.variants]]
```

Add `SLURM_PARTITION=academic` (or whichever partition you use) to any Slurm command. RRF seeds are fetched once per sweep, so each extra variant only costs the method itself: usually a few minutes for `seed_refs` (longer with `cocitation`), about 9 minutes for `walk`.

1. **Read the results.** The log ends with one row per variant. The same table is saved as `data/processed/pipeline/<sweep>-tune/summary.csv`, with an overall row and one row per year for each variant. Compare variants on `recall@30`, `map@30` and `ndcg@30`. With 520 queries, differences under about 0.005 are within noise.
2. **Try more variants.** Add a block to the sweep's list. `name` labels the row, and any other key overrides that method's settings. For `walk`, `relations` is merged into the base weights, so you only list the relations you change:

   ```toml
   [[seed_refs_sweep.variants]]
   name = "seeds-30-normalize-1"
   seeds = 30
   normalize = 1.0

   [[walk_sweep.variants]]
   name = "no-keyword-no-topic"
   relations = { keyword = 0.0, topic = 0.0 }
   ```

   Changing the list reruns the whole sweep.
3. **Adopt the winner.** Copy its settings into `[seed_refs]` or `[walk]`. The method's step then shows as stale and reruns when you next evaluate.
4. **Report on test.**

   ```bash
   make baseline_eval SLURM=1    # every method in evaluation.methods on the test queries
   make verify SLURM=1           # once baseline_eval has finished
   ```

   `verify` writes `comparisons.csv` (each method against RRF: difference, 95% bootstrap interval, p-value, per-query wins and losses, years better), `profile.csv` (median citation count of the recommendations, long-tail recall, leaked results), and `walk_seeds.csv` (how much the walk moves under other random seeds) to `data/processed/pipeline/verify/`.

Check progress with `make status`, or `make status SPLIT=tune` for the tune set.

See [data/README.md](data/README.md) for how the dataset is downloaded, parsed and structured.
    