# ==========================================
# Makefile - Project Commands Shortcuts
# ==========================================
# Uso: make [target]
# Ejemplo: make docker-build, make run-classification

.PHONY: help install test clean docker-build docker-run docker-viz docker-compose-up airflow-init kedro-viz

# Variables
PYTHON := python
KEDRO := kedro
DOCKER := docker
DOCKER_COMPOSE := docker-compose
IMAGE_NAME := protectomachineev1
IMAGE_TAG := latest

# Default target
.DEFAULT_GOAL := help

# ==========================================
# HELP
# ==========================================
help: ## Show this help message
	@echo "🚀 Proyecto Kedro ML - Comandos Disponibles"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

# ==========================================
# INSTALLATION & SETUP
# ==========================================
install: ## Install project dependencies
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

setup: install ## Full project setup
	$(PYTHON) -m dvc init --no-scm
	@echo "✅ Project setup complete"

# ==========================================
# KEDRO PIPELINES
# ==========================================
run-all: ## Run full pipeline
	$(KEDRO) run --pipeline=full_pipeline

run-regression: ## Run regression pipeline
	$(KEDRO) run --pipeline=data_science

run-classification: ## Run classification pipeline
	$(KEDRO) run --pipeline=all_classification

run-reporting: ## Run reporting pipeline
	$(KEDRO) run --pipeline=reporting

kedro-viz: ## Start Kedro-Viz
	$(KEDRO) viz run --host=0.0.0.0 --port=4141

# ==========================================
# TESTING
# ==========================================
test: ## Run all tests
	pytest tests/ -v

test-coverage: ## Run tests with coverage
	pytest --cov=src --cov-report=html --cov-report=term tests/

test-pipelines: ## Test only pipeline tests
	pytest tests/pipelines/ -v

# ==========================================
# CODE QUALITY
# ==========================================
lint: ## Run linting
	black src/ tests/
	isort src/ tests/
	flake8 src/ tests/

format: ## Format code
	black src/ tests/
	isort src/ tests/

# ==========================================
# DOCKER
# ==========================================
docker-build: ## Build Docker image
	$(DOCKER) build -t $(IMAGE_NAME):$(IMAGE_TAG) .

docker-run: ## Run pipeline in Docker
	$(DOCKER) run --rm -v $$(pwd)/data:/app/data $(IMAGE_NAME):$(IMAGE_TAG)

docker-viz: ## Run Kedro-Viz in Docker
	$(DOCKER) run -p 4141:4141 --rm $(IMAGE_NAME):$(IMAGE_TAG) \
		kedro viz run --host=0.0.0.0 --port=4141 --no-browser

docker-shell: ## Open shell in Docker container
	$(DOCKER) run -it --rm -v $$(pwd)/data:/app/data $(IMAGE_NAME):$(IMAGE_TAG) bash

docker-test: ## Run tests in Docker
	$(DOCKER) run --rm $(IMAGE_NAME):$(IMAGE_TAG) pytest tests/

docker-clean: ## Clean Docker resources
	$(DOCKER) container prune -f
	$(DOCKER) image prune -f

# ==========================================
# DOCKER COMPOSE
# ==========================================
docker-compose-up: ## Start all services with docker-compose
	$(DOCKER_COMPOSE) up -d

docker-compose-down: ## Stop all services
	$(DOCKER_COMPOSE) down

docker-compose-logs: ## View logs from all services
	$(DOCKER_COMPOSE) logs -f

docker-compose-restart: ## Restart all services
	$(DOCKER_COMPOSE) restart

# ==========================================
# DVC
# ==========================================
dvc-add-data: ## Track raw data with DVC
	$(PYTHON) -m dvc add data/01_raw

dvc-add-models: ## Track models with DVC
	$(PYTHON) -m dvc add data/06_models

dvc-push: ## Push data to DVC remote
	$(PYTHON) -m dvc push

dvc-pull: ## Pull data from DVC remote
	$(PYTHON) -m dvc pull

dvc-status: ## Check DVC status
	$(PYTHON) -m dvc status

dvc-dag: ## Show DVC pipeline DAG
	$(PYTHON) -m dvc dag

# ==========================================
# AIRFLOW
# ==========================================
airflow-init: ## Initialize Airflow database
	export AIRFLOW_HOME=$$(pwd)/airflow && \
	$(PYTHON) -m airflow db init

airflow-create-user: ## Create Airflow admin user
	export AIRFLOW_HOME=$$(pwd)/airflow && \
	$(PYTHON) -m airflow users create \
		--username admin \
		--password admin \
		--firstname Admin \
		--lastname User \
		--role Admin \
		--email admin@example.com

airflow-scheduler: ## Start Airflow scheduler
	export AIRFLOW_HOME=$$(pwd)/airflow && \
	$(PYTHON) -m airflow scheduler

airflow-webserver: ## Start Airflow webserver
	export AIRFLOW_HOME=$$(pwd)/airflow && \
	$(PYTHON) -m airflow webserver --port 8080

airflow-trigger: ## Trigger Airflow DAG manually
	export AIRFLOW_HOME=$$(pwd)/airflow && \
	$(PYTHON) -m airflow dags trigger kedro_ml_airbnb_pipeline

# ==========================================
# JUPYTER
# ==========================================
jupyter: ## Start Jupyter Notebook
	$(KEDRO) jupyter notebook

jupyter-lab: ## Start Jupyter Lab
	$(KEDRO) jupyter lab

# ==========================================
# CLEANING
# ==========================================
clean: ## Clean Python cache files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.log" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -exec rm -rf {} +
	find . -type d -name "htmlcov" -exec rm -rf {} +

clean-data: ## Clean intermediate data
	rm -rf data/02_intermediate/*
	rm -rf data/03_primary/*
	rm -rf data/04_feature/*
	rm -rf data/05_model_input/*
	rm -rf data/07_model_output/*
	@echo "⚠️  Cleaned intermediate data (kept raw and models)"

clean-all: clean clean-data docker-clean ## Clean everything

# ==========================================
# DOCUMENTATION
# ==========================================
docs: ## Generate project documentation
	@echo "📚 Documentation files:"
	@echo "  - README.md"
	@echo "  - DOCKER_GUIDE.md"
	@echo "  - DOCKER_README.md"
	@echo "  - DVC_GUIDE.md"
	@echo "  - AIRFLOW_GUIDE.md"

# ==========================================
# DEVELOPMENT
# ==========================================
dev-setup: install ## Setup development environment
	pip install black isort flake8 pytest pytest-cov
	@echo "✅ Development environment ready"

dev-watch: ## Watch for changes and run tests
	pytest-watch tests/

# ==========================================
# PRODUCTION
# ==========================================
prod-build: docker-build ## Build production image
	$(DOCKER) tag $(IMAGE_NAME):$(IMAGE_TAG) $(IMAGE_NAME):prod

prod-push: ## Push production image to registry
	$(DOCKER) push $(IMAGE_NAME):prod

# ==========================================
# UTILITIES
# ==========================================
check-env: ## Check environment variables
	@echo "🔍 Environment Check:"
	@echo "Python: $$($(PYTHON) --version)"
	@echo "Kedro: $$($(KEDRO) --version)"
	@echo "Docker: $$($(DOCKER) --version)"
	@echo "DVC: $$($(PYTHON) -m dvc version)"

list-pipelines: ## List available Kedro pipelines
	$(KEDRO) pipeline list

catalog-list: ## List data catalog entries
	$(KEDRO) catalog list

info: ## Show project information
	@echo "📊 Project: protectomachineev1"
	@echo "🐍 Python: $$($(PYTHON) --version)"
	@echo "🎯 Kedro: $$($(KEDRO) --version)"
	@echo "🐳 Docker: $(IMAGE_NAME):$(IMAGE_TAG)"
	@echo ""
	@echo "Available pipelines:"
	@$(KEDRO) pipeline list
