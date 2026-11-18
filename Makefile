CITEREC := uv run citerec
SAMPLE ?= 10
LOG_DIR := logs

SHELL := /bin/bash

# Submit any run target to Slurm on Turing with SLURM=1
SLURM           ?=
SLURM_PARTITION ?= short
SLURM_GRES      ?= gpu:1
SLURM_CPUS      ?= 8
SLURM_MEM       ?= 32g
SLURM_TIME      ?= 08:00:00
SLURM_ACCOUNT   ?=
SLURM_OPTS      := -p $(SLURM_PARTITION) --gres=$(SLURM_GRES) -c $(SLURM_CPUS) \
                   --mem=$(SLURM_MEM) -t $(SLURM_TIME) $(if $(SLURM_ACCOUNT),-A $(SLURM_ACCOUNT))

# Run citerec with arguments $(2), logging to $(LOG_DIR)/$(1).log
ifeq ($(SLURM),)
define run
	@mkdir -p $(LOG_DIR)
	set -o pipefail; PYTHONUNBUFFERED=1 $(CITEREC) $(2) 2>&1 | tee $(LOG_DIR)/$(1).log
endef
else
define run
	@mkdir -p $(LOG_DIR)
	@jobid=$$(sbatch --parsable -J citerec-$(1) $(SLURM_OPTS) -o $(LOG_DIR)/$(1).log \
		--wrap "PYTHONUNBUFFERED=1 $(CITEREC) $(2)") && \
	echo "Submitted '$(1)' as Slurm job $$jobid -> $(LOG_DIR)/$(1).log" && \
	echo "  follow: tail -f $(LOG_DIR)/$(1).log   status: squeue -j $$jobid   cancel: scancel $$jobid"
endef
endif

STEPS := preprocess bm25 specter2 eval_queries baseline_eval

.DEFAULT_GOAL := help
.PHONY: help pipeline $(STEPS) status sample sample-status

help:
	@echo "Run targets (add SLURM=1 to submit to Turing):"
	@echo "  make pipeline              run every unfinished step"
	@echo "  make <step>                run one step and its dependencies: $(STEPS)"
	@echo "  make force-<step>          rebuild one step from scratch"
	@echo "  make sample SAMPLE=10      run everything on SAMPLE seed papers per year"
	@echo "Status targets (always local):"
	@echo "  make status                show each step's progress"
	@echo "  make sample-status         same, for the sample run"

pipeline:
	$(call run,pipeline,run)

$(STEPS):
	$(call run,$@,run $@)

force-%:
	$(call run,force-$*,run $* --force $*)

sample:
	$(call run,sample-$(SAMPLE),--sample $(SAMPLE) run)

status:
	@$(CITEREC) status

sample-status:
	@$(CITEREC) --sample $(SAMPLE) status
