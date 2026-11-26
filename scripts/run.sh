sudo rm -r data/snapshots/
mkdir data/snapshots/
uv run src/generate-train-data.py
uv run scripts/generate-labels.py
uv run src/model.py
