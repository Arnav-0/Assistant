.PHONY: dev test docker-up docker-down install lint

install:
	uv sync --all-extras

dev:
	uv run uvicorn src.assistant.main:app --reload --host 0.0.0.0 --port 8100

chat:
	uv run python -m cli.chat

test:
	uv run pytest -v

lint:
	uv run ruff check src/ cli/ tests/
	uv run ruff format --check src/ cli/ tests/

format:
	uv run ruff check --fix src/ cli/ tests/
	uv run ruff format src/ cli/ tests/

docker-up:
	docker compose up -d

docker-down:
	docker compose down

health:
	curl -s http://localhost:8100/health | python3 -m json.tool
