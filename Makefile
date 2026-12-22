BIN := .venv/bin
.PHONY: setup setup-transformer data train train-fast finetune test lint api ui mlflow docker audit
setup:
	python3 -m venv .venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt -e .
setup-transformer:
	$(BIN)/pip install -r requirements-transformer.txt
data:
	$(BIN)/ticketclf download
	$(BIN)/ticketclf prepare
train:            ## all candidates incl. sentence embeddings (needs setup-transformer)
	$(BIN)/ticketclf train
train-fast:       ## classic models only, no PyTorch
	$(BIN)/ticketclf train --no-transformer
finetune:
	$(BIN)/python scripts/finetune_transformer.py
test:
	$(BIN)/pytest
lint:
	$(BIN)/ruff check . && $(BIN)/ruff format --check .
api:
	$(BIN)/uvicorn ticketclf.api:app --reload --port 8000
ui:
	$(BIN)/streamlit run app/streamlit_app.py
mlflow:
	$(BIN)/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
docker:
	docker compose up --build
audit:  # see docs/security-exceptions.md for the one documented exception
	$(BIN)/python scripts/check_security_exceptions.py
	$(BIN)/pip-audit -r requirements.txt -r requirements-mlops.txt -r requirements-transformer.txt --ignore-vuln CVE-2026-137940
