## Machine Generated Text Detection

This project implements and evaluates methods for detecting machine-generated text across domains.

python -m venv .venv
source .venv/bin/activate       # macOS/Linux
.venv\Scripts\activate          # Windows



1. Install dependencies:
```bash
pip install -r requirements.txt
pip install datasets tqdm
```
2. Run:
```bash
python src/data_prep.py
```
This will automatically download dataset and save processed human/machine text samples to `data/processed/`.

will generate data/processed/turing_train.jsonl and turing_test.jsonl.

Run evaluation

python src/evaluate_detectors.py


Output

Accuracy for each detector

ROC curve visualization
