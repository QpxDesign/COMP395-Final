sudo rm data/snapshots/*
uv run src/generate-data.py
uv run scripts/generate-labels.py
uv run src/model.py
