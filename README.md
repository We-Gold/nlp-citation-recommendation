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

See [data/README.md](data/README.md) for how the dataset is downloaded, parsed and structured.
