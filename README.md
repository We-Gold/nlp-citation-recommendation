# nlp-citation-recommendation
Citation recommendation based on the OpenAlex graph dataset, focused on Sociology and Political Science.

## Turing setup

```bash
make turing-setup
make turing-setup SLURM=1 # Definitely do it this way 
```

Installs [uv](https://docs.astral.sh/uv/) if it's missing, downloads and unzips the processed data from Google Drive into `data/processed/`, runs `uv sync`, then builds the preprocess, BM25 and SPECTER2 steps. Logs go to `logs/` (`data.log`, `turing-setup.log`), and rerunning resumes where it stopped.

See [data/README.md](data/README.md) for how the dataset is downloaded, parsed and structured.
