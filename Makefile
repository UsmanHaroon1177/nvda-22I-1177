# Single-command entry points.
#   make test / make train  — from the host they run inside the running `app` container;
#                             inside the container they run directly.
COMPOSE ?= docker compose

.PHONY: test train up down logs ps export-evidence local-test

test:            ## run the test suite
	@if [ -f /.dockerenv ]; then python -m pytest -p no:cacheprovider; \
	else $(COMPOSE) exec -T app python -m pytest -p no:cacheprovider; fi

train:           ## train on currently visible data (replay history if present, else DATASET_PATH)
	@if [ -f /.dockerenv ]; then python -m nvda.train --source auto --manifest $${EVIDENCE_PATH:-/evidence}/model_manifest.json; \
	else $(COMPOSE) exec -T app python -m nvda.train --source auto --manifest /evidence/model_manifest.json; fi

up:
	$(COMPOSE) up --build -d

down:            ## stops containers; named volumes (state, evidence, mlflow) are kept
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f app

ps:
	$(COMPOSE) ps

local-test:
	python -m pytest

export-evidence: ## copy runtime evidence from the named volume into ./evidence/runtime
	mkdir -p evidence/runtime && docker cp $$($(COMPOSE) ps -q app):/evidence/. evidence/runtime/
