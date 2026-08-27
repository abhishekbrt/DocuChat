.PHONY: install run test lint docker

install:
	python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	python3 -m pip install -e ".[dev]"

run:
	uvicorn docuchat.api:app --reload

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

docker:
	docker compose up --build
