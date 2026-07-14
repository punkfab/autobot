# autobot — task-specific robot configuration search. Configure a machine, sim the
# task, iterate the config for fitness.
#   make check    run the validation gate (compose a known-good machine + evaluate it)
#   make search   run the place-at-height search, print the ranked machines
#   make help     list all targets
PY ?= python3

.PHONY: help check search demo clean
.DEFAULT_GOAL := help

help: ## list targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

check: ## gate: a known-good candidate composes, loads in MuJoCo, and evaluates feasible
	$(PY) scripts/check_compose.py

search: ## run the place-at-height config search; print ranked feasible machines + winner
	$(PY) scripts/search_demo.py

demo: ## compose + export the recommended machine's MJCF (and render if a display is present)
	$(PY) scripts/search_demo.py --export

clean: ## remove generated artifacts
	rm -rf exports/* __pycache__ */__pycache__ autobot/__pycache__
	@touch exports/.gitkeep
