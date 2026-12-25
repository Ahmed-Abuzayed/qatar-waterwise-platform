# Shortcuts for the commands in the README. Run "make" to see the list.
# All targets use the virtual environment in .venv and create it when needed.

PYTHON ?= python3
BIN := .venv/bin

.DEFAULT_GOAL := help
.PHONY: help install data database dashboard api api-docs test test-slow lint format evaluate evaluate-quick report docker clean

help: ## Show this list
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

$(BIN)/.installed: requirements.txt pyproject.toml
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -r requirements.txt
	touch $@

install: $(BIN)/.installed ## Create .venv and install all packages

data: install ## Generate the simulated year of meter data
	$(BIN)/python scripts/generate_demo_data.py

database: install ## Create the database and train the models (about a minute)
	$(BIN)/python scripts/initialize_database.py

dashboard: install ## Start the dashboard on http://localhost:8501
	$(BIN)/streamlit run app/streamlit_app.py

api: install ## Start the API on http://localhost:8000/docs
	$(BIN)/uvicorn src.waterwise.api.main:app --reload

api-docs: install ## Refresh the examples in docs/api.md with new answers of the API
	$(BIN)/python scripts/update_api_docs.py

test: install ## Run the tests
	$(BIN)/python -m pytest

test-slow: install ## Run a small evaluation from start to end as a test
	$(BIN)/python -m pytest -m slow

lint: install ## Check style and formatting
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: install ## Format the code
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

evaluate: install ## Run the full evaluation (several minutes, replaces the published results)
	$(BIN)/python scripts/run_evaluation.py

evaluate-quick: install ## Run a small evaluation in evaluation/quick
	$(BIN)/python scripts/run_evaluation.py --quick

report: install ## Rebuild charts, report and README numbers from the saved results
	$(BIN)/python scripts/run_evaluation.py --report-only

docker: ## Start dashboard and API in containers
	docker compose up --build

clean: ## Remove caches and trial runs. Data and database stay
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov evaluation/quick
	find app scripts src tests -name __pycache__ -type d -prune -exec rm -rf {} +
