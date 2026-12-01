SPLIT ?=
CITEREC := uv run citerec $(if $(SPLIT),--split $(SPLIT))
SAMPLE ?= 10
# Logs and job names carry the split, so runs on different query sets don't overwrite each other
RUN_SUFFIX := $(if $(SPLIT),-$(SPLIT))
LOG_DIR := logs

SHELL := /bin/bash

# uv's installer puts it in ~/.local/bin, which may not be on PATH yet
export PATH := $(HOME)/.local/bin:$(PATH)

# Submit any run target to Slurm on Turing with SLURM=1
SLURM           ?=
SLURM_PARTITION ?= short
SLURM_GRES      ?= gpu:1
SLURM_CPUS      ?= 8
SLURM_MEM       ?= 32g
SLURM_TIME      ?= 08:00:00
SLURM_ACCOUNT   ?=
SLURM_NODE      ?=
# Slurm job id to wait for before starting, e.g. SLURM_AFTER=2618911 (runs once that job ends, however it ends)
SLURM_AFTER     ?=
# Expanded when a target runs, so targets can override any SLURM_* default below
SLURM_OPTS       = -p $(SLURM_PARTITION) $(if $(SLURM_GRES),--gres=$(SLURM_GRES)) -c $(SLURM_CPUS) \
                   --mem=$(SLURM_MEM) -t $(SLURM_TIME) $(if $(SLURM_ACCOUNT),-A $(SLURM_ACCOUNT)) \
                   $(if $(SLURM_NODE),-w $(SLURM_NODE)) $(if $(SLURM_AFTER),--dependency=afterany:$(SLURM_AFTER))

# Run citerec with arguments $(2), logging to $(LOG_DIR)/$(1).log
ifeq ($(SLURM),)
define run
	@mkdir -p $(LOG_DIR)
	set -o pipefail; PYTHONUNBUFFERED=1 $(CITEREC) $(2) 2>&1 | tee $(LOG_DIR)/$(1)$(RUN_SUFFIX).log
endef
else
define run
	@mkdir -p $(LOG_DIR)
	@jobid=$$(sbatch --parsable -J citerec-$(1)$(RUN_SUFFIX) $(SLURM_OPTS) -o $(LOG_DIR)/$(1)$(RUN_SUFFIX).log \
		--wrap "PYTHONUNBUFFERED=1 $(CITEREC) $(2)") && \
	echo "Submitted '$(1)$(RUN_SUFFIX)' as Slurm job $$jobid -> $(LOG_DIR)/$(1)$(RUN_SUFFIX).log" && \
	echo "  follow: tail -f $(LOG_DIR)/$(1)$(RUN_SUFFIX).log   status: squeue -j $$jobid   cancel: scancel $$jobid"
endef
endif

STEPS := preprocess bm25 specter2 rrf graph walk most_cited seed_refs train_queries relation_weights ppr rerank eval_queries \
         baseline_eval graph_coverage verify walk_sweep seed_refs_sweep ppr_sweep

# The graph steps hold the graph and embeddings in memory. PageRank runs on the GPU, and so do the
# evaluations that score it; the rest of the graph steps only need CPUs
CPU_STEPS := graph walk most_cited seed_refs graph_coverage walk_sweep seed_refs_sweep
GPU_GRAPH_STEPS := relation_weights ppr rerank ppr_sweep baseline_eval verify
GRAPH_STEPS := $(CPU_STEPS) $(GPU_GRAPH_STEPS)
$(CPU_STEPS) $(addprefix force-,$(CPU_STEPS)): SLURM_GRES =
$(GRAPH_STEPS) $(addprefix force-,$(GRAPH_STEPS)) walk-eval: SLURM_MEM = 64g

# Processed OpenAlex tables, shared as a flat zip of parquet files on Google Drive
DATA_DIR := data/processed
DATA_ZIP := $(DATA_DIR)/processed.zip
DATA_URL := https://drive.google.com/file/d/1g4CXINUHVILFuerB-5ZpTHsMXAU5rUzP/view?usp=drive_link
SETUP_STEPS := preprocess bm25 specter2

.DEFAULT_GOAL := help
.PHONY: help info uv data turing-setup pipeline $(STEPS) walk-eval status score sample sample-status

help:
	@echo "Setup:"
	@echo "  make uv                    install uv if it's missing"
	@echo "  make data                  download and unzip the processed tables (skipped if present)"
	@echo "  make turing-setup          make uv and data, uv sync, then build: $(SETUP_STEPS)"
	@echo "Run targets (add SLURM=1 to submit to Turing):"
	@echo "  make info                  show the machine and GPU a run would use"
	@echo "  make pipeline              run every unfinished step"
	@echo "  make <step>                run one step and its dependencies: $(STEPS)"
	@echo "  make force-<step>          rebuild one step from scratch"
	@echo "  make sample SAMPLE=10      evaluate SAMPLE papers per year (on the full corpus if built,"
	@echo "                            else on a corpus of those papers and their citations)"
	@echo "  make walk-eval             build the graph if needed, then score the walk baseline (with the others)"
	@echo "  make verify                significance, popularity, long-tail and leakage checks on baseline_eval"
	@echo "  make walk_sweep SPLIT=tune compare the [walk_sweep] variants on the tune queries"
	@echo "  make seed_refs_sweep SPLIT=tune   same for the [seed_refs_sweep] variants"
	@echo "  make ppr_sweep SPLIT=tune  same for the [ppr_sweep] variants (on a GPU)"
	@echo "  make relation_weights      learn ppr's relation weights and settings on train papers (on a GPU)"
	@echo "  make rerank                train the LambdaMART reranker on train papers (on a GPU)"
	@echo "  SPLIT=tune|train           run any evaluation target on another query set (default: test)"
	@echo "Status targets (always local):"
	@echo "  make status                show each step's progress"
	@echo "  make score METRICS=...     score the saved test rankings at other cutoffs (no rerun)"
	@echo "  make sample-status         same, for the sample run"

uv:
	@mkdir -p $(LOG_DIR)
	@set -o pipefail; { \
		if command -v uv >/dev/null; then \
			echo "uv already installed: $$(uv --version)"; \
		else \
			echo "Installing uv" && curl -LsSf https://astral.sh/uv/install.sh | sh && \
			echo "Installed $$(uv --version)"; \
		fi; \
	} 2>&1 | tee $(LOG_DIR)/uv.log

# Always runs where make is invoked (the login node on Turing), since compute nodes may lack internet
data: uv
	@mkdir -p $(LOG_DIR) $(DATA_DIR)
	@set -o pipefail; { \
		if [ -f $(DATA_DIR)/works.parquet ]; then \
			echo "Processed tables already in $(DATA_DIR); skipping download"; \
		else \
			echo "Downloading processed tables to $(DATA_ZIP)"; \
			uvx gdown --continue "$(DATA_URL)" -O $(DATA_ZIP) && \
			echo "Unzipping into $(DATA_DIR)" && \
			unzip -o $(DATA_ZIP) -d $(DATA_DIR) && \
			rm $(DATA_ZIP) && \
			echo "Done: $$(ls $(DATA_DIR)/*.parquet | wc -l) tables in $(DATA_DIR)"; \
		fi; \
	} 2>&1 | tee $(LOG_DIR)/data.log

turing-setup: uv data
	set -o pipefail; uv sync 2>&1 | tee $(LOG_DIR)/turing-setup-sync.log
	$(call run,turing-setup,run $(SETUP_STEPS))

info:
	$(call run,info,info)

pipeline:
	$(call run,pipeline,run)

$(STEPS):
	$(call run,$@,run $@)

force-%:
	$(call run,force-$*,run $* --force $*)

# The walk runs at search time, so scoring it means running the evaluation, which builds graph and walk first
walk-eval:
	$(call run,walk-eval,run graph walk baseline_eval)

sample:
	$(call run,sample-$(SAMPLE),--sample $(SAMPLE) run)

status:
	@$(CITEREC) status

# Score the saved test rankings at other cutoffs, e.g. make score METRICS="map@10 ndcg@10"
METRICS ?= map@5 map@10 map@50 map@100 trec_map@5 trec_map@10 trec_map@50 trec_map@100 trec_map@500 ndcg@5 ndcg@10 ndcg@50 ndcg@100 ndcg@500
score:
	@$(CITEREC) score $(METRICS)

sample-status:
	@$(CITEREC) --sample $(SAMPLE) status
