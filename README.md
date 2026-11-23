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

Builds the heterogeneous graph (works linked by citations, related works, authors, institutions, venues, topics, keywords and funders) as CSR arrays under `graph/`. It then scores the cosine-similarity-weighted random walks against BM25, SPECTER2 and RRF, writing the results to `baseline_eval/summary.csv`. Neither step needs a GPU, so both jobs request CPU only with 64 GB of memory. Walk settings live in `[walk]` and `[walk.relations]` in `configs/pipeline.toml`.

## Query sets, verification and tuning

Evaluation papers come from one shuffled order per year, split into `test` (20 per year, the reported numbers), `tune` (20 per year, for choosing settings) and `train` (100 per year, for learned models). They never overlap. Steps that use queries write to `<step>-<split>/` for any split other than test.

```bash
make baseline_eval SLURM=1             # every method on the test queries
make verify SLURM=1                    # significance vs RRF, popularity, long-tail recall, leakage, walk seed spread
make walk_sweep SPLIT=tune SLURM=1     # compare the [walk_sweep] variants on the tune queries
```

Pick walk settings from the tune sweep, put them in `[walk]`, then rerun `baseline_eval` and `verify` on test.

See [data/README.md](data/README.md) for how the dataset is downloaded, parsed and structured.
    