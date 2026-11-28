sudo rm -r data/snapshots/
mkdir data/snapshots/
sudo rm -r data/validation
mkdir data/validation
uv run src/generate-train-data.py
uv run scripts/generate-labels.py
uv run src/model.py
uv run src/generate-validation-data.py
