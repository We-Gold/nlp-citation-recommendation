# nlp-citation-recommendation
Citation recommendation based on the OpenAlex graph dataset, focused on Sociology and Political Science. We use 5,853,202 works covering more than 200 years.

See our [Report](docs/NLP_Final_Report.pdf) and [Presentation](https://docs.google.com/presentation/d/1jwWDiaSNRqacUY1h_OdVWwbxvmIyGQus/edit?usp=sharing&rtpof=true&sd=true).

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/figures/citation-graph.png" width="400" alt="Works link to authors, institutions, venues, topics, keywords and funders, and cite other works">
      <br>
      <em>The heterogeneous graph: works cite each other and link to other node types, like authors and institutions.</em>
    </td>
    <td width="50%" valign="top">
      <h3>Example Works</h3>
      <!-- <br><br> -->
      <strong>Year:</strong> 1890<br>
      <strong>Title:</strong> The Right to Privacy<br>
      <strong>Authors:</strong> Warren &amp; Brandeis<br>
      <strong>Citations:</strong> 4,092
      <br><br>
      <strong>Year:</strong> 2025<br>
      <strong>Title:</strong> Fighting Climate Change: International Attitudes toward Climate Policies<br>
      <strong>Authors:</strong> Dechezleprêtre, Fabre, Kruse et al.<br>
      <strong>Citations:</strong> 224
    </td>
  </tr>
</table>

## Results

| Method | Recall@30 | Recall@100 | Recall@500 | Precision@15 | MAP@10 | MAP@100 | nDCG@10 | nDCG@100 |
|---|---|---|---|---|---|---|---|---|
| Most Cited | 0.014 | 0.031 | 0.070 | 0.009 | – | – | – | – |
| BM25 | 0.074 | 0.127 | 0.214 | 0.050 | 0.025 | 0.032 | 0.082 | 0.100 |
| SPECTER2 | 0.098 | 0.166 | 0.287 | 0.061 | 0.029 | 0.039 | 0.095 | 0.122 |
| RRF (BM25 + SPECTER2) | 0.114 | 0.184 | 0.305 | 0.076 | – | – | – | – |
| Cosine Similarity Random Walk | 0.141 | 0.306 | 0.542 | 0.097 | 0.049 | 0.071 | 0.148 | 0.209 |
| PPR | 0.217 | 0.362 | 0.545 | 0.134 | 0.056 | 0.094 | 0.177 | 0.253 |
| PPR + Reranker (LambdaMART) | **0.268** | **0.417** | **0.595** | **0.174** | **0.087** | **0.134** | **0.247** | **0.314** |

See the [report](docs/NLP_Final_Report.pdf) for more details.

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
| `ppr` | Approximate personalized PageRank from the RRF seeds over the whole heterogeneous graph (see below) | `[ppr]`, `[ppr.relations]` |
| `rerank` | LambdaMART reranker over the pooled `ppr`, `seed_refs` and RRF candidates, trained on train papers (see below) | `[rerank]` |

<p align="center">
  <img src="docs/figures/retrieval-fusion.png" width="800" alt="BM25 and SPECTER2 tokenize the same sentence differently, and their ranked lists merge into one by summed reciprocal rank">
  <br>
  <em>Left: how BM25 and SPECTER2 each tokenize a query. Right: RRF merges their rankings by summing reciprocal ranks.</em>
</p>

## Personalized PageRank

<p align="center">
  <img src="docs/figures/walk-method.png" width="700" alt="A graph of works, authors, venues and topics with four seed works, before and after walking">
  <br>
  <em>Walks start from the seed works (left), and the works they visit most often rank highest (right).</em>
</p>

```bash
make graph SLURM=1                          # once, on CPU: the graph now stores links oldest first
make ppr_sweep SPLIT=tune SLURM=1           # compare the [[ppr_sweep.variants]] on a GPU
```

`ppr` ranks works by personalized PageRank, starting from the top `seeds` RRF results weighted by their RRF scores. From a work, a walk stops with probability `alpha`, or else follows a relation chosen by its weight in `[ppr.relations]` to a uniformly chosen linked work. Following the FORA algorithm, forward push first spreads the mass exactly until each node's leftover is below `r_max` times its link count; then about `walks` random walks estimate where the leftover ends up (`walks = 0` ranks by the pushed mass alone). Only works published before the query are reachable: every list of linked works is stored oldest first, so the visible ones are found by binary search. It runs in PyTorch on the GPU when there is one (`device = "auto"`), so `ppr`, `ppr_sweep`, `baseline_eval` and `verify` request a GPU on Slurm.

### Learned relation weights

```bash
make relation_weights SLURM=1               # learn the weights on train papers, on a GPU
```

`relation_weights` fits `[ppr.relations]` on the first `queries_per_year` train papers of each year (never tune or test). Each relation's weight starts at how often one step from a seed through it lands on a true citation. Then, one relation at a time, it tries each of `factors` on that weight (0 drops the relation), and one setting at a time, each value in `settings` (`seed_mass`, `seed_degree`, `alpha`), keeping the best change if it raises `metric` by at least `min_gain`. Settings live in `[relation_weights]`; while fitting, PageRank uses `fixed` over the rest of `[ppr]`. It writes `relation_weights/weights.json` (hit rates, starting and learned weights, learned settings, and their scores) and `history.csv` (every trial), which together show how much each kind of link matters.

`[ppr]` uses the learned weights and settings (`relations = "learned"`, which also replaces `seed_mass`, `seed_degree` and `alpha`), since learned weights beat the hand-set ones on tune; set a `[ppr.relations]` table instead to use your own. Steps that need the learned weights learn them first, so `make ppr_sweep SPLIT=tune SLURM=1` runs `relation_weights` if it hasn't run yet.

## LambdaMART reranker

`rerank` pools the top `pool_depth` works from `ppr` and from `seed_refs` and the top `rrf_depth` from RRF, then reorders them with a LightGBM LambdaMART model (nDCG@30). Each candidate's features are its rank in each of the three methods, its SPECTER2 similarity to the query, its citation count from works published before the query (today's count would leak later citations), and its age. It trains on the first `queries_per_year` train papers of each year, holding out every `holdout_every`-th one to stop training, and logs feature importance and held-out recall@30 against each method. It writes `rerank/model.txt` and `rerank/importance.json`.

```bash
uv sync                                     # on the login node: installs LightGBM, since compute nodes may lack internet
make rerank SLURM=1                         # build features and train, on a GPU
make verify SLURM=1                         # evaluate every method, rerank included, on test
```

To queue a job behind a running one, pass its job id: `make verify SLURM=1 SLURM_AFTER=<job id>` starts once that job ends, however it ends.

## Query sets

<p align="center">
  <img src="docs/figures/evaluation-split.png" width="700" alt="A query paper on a timeline, with later works hidden, above a sample of papers drawn from each year">
  <br>
  <em>Top: a query can only reach works published before it, and its own citations are hidden. Bottom: query papers are sampled from every year.</em>
</p>

Evaluation papers come from one shuffled order per year, split into `test` (20 per year, the reported numbers), `tune` (20 per year, for choosing settings) and `train` (100 per year, for learned models). The sets never overlap. Add `SPLIT=tune` or `SPLIT=train` to any evaluation target to run on another set. Its outputs go to `<step>-<split>/` and its log to `logs/<step>-<split>.log`; test keeps the plain names.

Choose settings on `tune` only, and run `test` once settings are fixed, so the reported numbers aren't tuned to the test papers.

## Tuning a method

Each sweep scores a method's current settings (`base`) and every variant listed in `configs/pipeline.toml` on one query set:

```bash
make seed_refs_sweep SPLIT=tune SLURM=1    # [[seed_refs_sweep.variants]]
make walk_sweep SPLIT=tune SLURM=1         # [[walk_sweep.variants]]
make ppr_sweep SPLIT=tune SLURM=1          # [[ppr_sweep.variants]], on a GPU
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
3. **Adopt the winner.** Copy its settings into `[seed_refs]`, `[walk]` or `[ppr]`. The method's step then shows as stale and reruns when you next evaluate.
4. **Report on test.**

   ```bash
   make baseline_eval SLURM=1    # every method in evaluation.methods on the test queries
   make verify SLURM=1           # once baseline_eval has finished
   ```

   `verify` writes `comparisons.csv` (each method against RRF: difference, 95% bootstrap interval, p-value, per-query wins and losses, years better), `profile.csv` (median citation count of the recommendations, long-tail recall, leaked results), and `walk_seeds.csv` (how much the walk moves under other random seeds) to `data/processed/pipeline/verify/`.

Check progress with `make status`, or `make status SPLIT=tune` for the tune set.

See [data/README.md](data/README.md) for how the dataset is downloaded, parsed and structured.
    