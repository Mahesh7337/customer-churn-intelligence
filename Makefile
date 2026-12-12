.PHONY: up down migrate ingest train score test lint

up:
	docker compose up -d --build

down:
	docker compose down

migrate:
	alembic -c backend/alembic.ini upgrade head

ingest:
	python backend/scripts/ingest.py

train:
	python -m ml.train

score:
	python backend/scripts/score_all.py

test:
	pytest -q

lint:
	ruff check .
