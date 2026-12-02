# data/raw/  [Original data, read only]

- **Purpose:** the dataset exactly as received
- **Read by:** `src/load_data.py` (path set in `config.yaml`)
- **Rule:** never edit or overwrite these files. Every run starts from them
- **Git:** the CSV is git-ignored; Git keeps its `.dvc` pointer and the data lives on DagsHub (`dvc pull`). Never commit personal or confidential data
