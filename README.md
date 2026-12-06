# Fine-tuned IndoBERT for Sentiment Analysis of YouTube Comments on Indonesia's Child Social Media Restriction

This repository contains the code, trained models, and evaluation outputs for our study on public sentiment toward Indonesia's policy restricting social media accounts for children under 16 (PP Tunas / Permenkomdigi No. 9/2026). We fine-tune **IndoBERT** (`indobenchmark/indobert-base-p2`) on Indonesian YouTube comments and compare it with TF-IDF baselines (Linear SVM, Complement Naive Bayes, k-NN).

## Results (test set, n = 226)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **IndoBERT (5 seeds, mean ± std)** | **0.707 ± 0.023** | **0.703 ± 0.022** |
| TF-IDF + Complement NB | 0.699 | 0.690 |
| TF-IDF + Linear SVM | 0.686 | 0.684 |
| TF-IDF + k-NN | 0.633 | 0.629 |

Per-class precision/recall/F1: `outputs/tables/results_main.md`. Confusion matrices: `outputs/figures/cm_*.png`.

## Dataset

- 4,935 comments (top-level and replies) collected with the YouTube Data API v3 from 75 videos published 28 Mar – 30 Sep 2026; 4,521 remained after cleaning and de-duplication (`outputs/tables/data_funnel.csv`).
- 3,000 comments were annotated as *positive*, *negative*, *neutral*, or *irrelevant* following `PEDOMAN_ANOTASI.md`. Inter-annotator agreement on a blind 400-comment subset: Cohen's κ = 0.588 (3 sentiment classes, moderate).
- 2,251 labeled sentiment comments (negative 39.5%, positive 37.5%, neutral 23.0%), split 80:10:10 stratified into 1,800 / 225 / 226.
- Raw collected data and annotation sheets are **not** included. Prediction files in `outputs/predictions/` contain only comment IDs and comment text (no account names). The 75 source videos are listed in `config/videos_selected.csv`.

## Repository structure

```
config/            parameters (params.yaml), search keywords, selected videos
src/               pipeline scripts (collection → cleaning → annotation → split → training → evaluation)
tests/             unit tests for preprocessing
outputs/models/    trained models
  indobert_best/   fine-tuned IndoBERT (best seed on validation; stored with Git LFS)
  baseline_*.joblib  TF-IDF + SVM / NB / k-NN pipelines
outputs/metrics/   kappa, tuning results, per-seed scores
outputs/tables/    tables used in the paper
outputs/figures/   confusion matrices and sentiment distribution charts
outputs/predictions/ test-set predictions and predictions on unlabeled comments
```

## Setup

Requires Python 3.10+ and (for training) an NVIDIA GPU. Install [Git LFS](https://git-lfs.com) before cloning so the model weights download correctly.

```bash
git lfs install
git clone https://github.com/ArT3myss/fine-tuned-Indobert.git
cd fine-tuned-Indobert
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA version
pip install -r requirements.txt
pytest -q tests
```

## Using the trained models

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, joblib, sys
sys.path.append("src")
from preprocess import clean_for_bert, clean_for_tfidf

texts = ["anak di bawah 16 tahun memang perlu dibatasi main medsos"]

# IndoBERT
path = "outputs/models/indobert_best"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
enc = tok([clean_for_bert(t) for t in texts], truncation=True, max_length=128,
          padding=True, return_tensors="pt")
with torch.no_grad():
    pred = model(**enc).logits.argmax(-1).tolist()
print([model.config.id2label[i] for i in pred])   # negatif / netral / positif

# TF-IDF baseline
svm = joblib.load("outputs/models/baseline_svm.joblib")
print(svm.predict([clean_for_tfidf(t) for t in texts]))
```

## Reproducing the pipeline

Data collection needs a YouTube Data API v3 key: copy `.env.example` to `.env` and fill in `YOUTUBE_API_KEY`. Run from `src/`:

| Step | Command |
|---|---|
| Search candidate videos / finalize selection | `python yt_search_videos.py`, then `python yt_search_videos.py --finalize` |
| Collect comments | `python yt_fetch_comments.py` |
| Clean and de-duplicate | `python filter_dedup.py` |
| Create annotation sheets | `python make_annotation_sheet.py` |
| Merge labels, compute kappa | `python merge_labels_kappa.py` |
| Stratified split (seed 42) | `python split_data.py` |
| TF-IDF baselines (5-fold grid search on train) | `python baseline_tfidf.py` |
| IndoBERT tuning (lr × batch, 4 epochs) | `python train_indobert.py --mode tune` |
| IndoBERT final (5 seeds) | `python train_indobert.py --mode final` |
| Evaluation tables and figures | `python evaluate.py` |
| Sentiment distribution on unlabeled comments | `python predict_distribution.py` |

Hyperparameters are in `config/params.yaml`. The test set is used only for final scores; model selection uses the validation set.

## Privacy

Only comment text, timestamp, video ID, and comment ID are stored. Account names and profile links are never collected. Raw data and API keys are excluded via `.gitignore`.
