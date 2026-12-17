# Classification Newspaper NLP

Four-class news classification on the [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)
dataset (World, Sports, Business, Sci/Tech), covering the full pipeline from
data exploration to a trained recurrent classifier and classical baselines.

## Overview

The project pairs a notebook workflow with a reusable `src/` package:

| Stage | Notebook | Code |
| --- | --- | --- |
| Raw data exploration | `01_data_exploration.ipynb` | `src/data/load_data.py` |
| EDA and preprocessing | `02_eda_preprocessing.ipynb` | `src/preprocessing/` |
| Tokenization experiments | `03_text_preprocessing.ipynb` | `src/preprocessing/` |
| Text representations | `04_text_representation.ipynb` | `src/features/` |
| Recurrent classifier | `05_rnn_classification.ipynb` | `src/models.py`, `src/train.py`, `src/evaluate.py` |
| Classical baselines | `06_baseline_comparison.ipynb` | `src/baselines.py` |

## Project structure

```
app/                 Streamlit demo
artifacts/           Trained model and metrics (generated, not tracked)
data/                Cleaned Parquet splits (generated, not tracked)
notebooks/           Numbered analysis notebooks
src/
  config.py          Paths, labels, and training hyperparameters
  data/load_data.py  AG News download, cleaning, and stratified splits
  preprocessing/     Cleaning, tokenization, stemming, lemmatization
  features/          One-hot, BoW, TF-IDF, Word2Vec, GloVe
  models.py          TextVectorization + Embedding + LSTM + Dropout + Dense
  train.py           Training with early stopping and best-model checkpointing
  evaluate.py        Accuracy, macro P/R/F1, confusion matrix
  baselines.py       BoW / TF-IDF / Word2Vec + logistic regression baselines
tests/               Unit tests (unittest)
```

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Data

The raw dataset is downloaded from Hugging Face on first use and cleaned into
two Parquet files (`data/train_clean.parquet`, `data/test_clean.parquet`).
These files are generated, not committed.

```bash
python -c "from src.data import AGNewsDataLoader; AGNewsDataLoader().process_and_save()"
```

The notebooks reuse the cached Parquet files. If you change
`src/preprocessing/text_preprocessing.py`, set `REBUILD_PROCESSED_DATA = True`
in the notebook (or rerun the command above) so the cache matches the cleaner.

## Model

```
text -> TextVectorization (30k tokens, 128 positions, fitted on train only)
     -> Embedding (100d, masked)
     -> LSTM (64 units)
     -> Dropout (0.3)
     -> Dense (4, softmax)
```

Adam with learning rate `1e-3`, batch size 64, up to 15 epochs, early stopping
on `val_loss` with patience 3, best weights restored. The vectorizer lives
inside the saved model, so it can classify raw strings without extra plumbing.

## Results

Results are written to `artifacts/` when the notebooks run. All numbers below
come from the official 7,600-example test split, evaluated once after model
selection on the validation split.

| Model | Test accuracy | Test macro F1 | Train time |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.9105 | 0.9104 | ~5 s |
| LSTM (this project) | 0.9101 | 0.9101 | ~24 min (CPU) |
| Bag of words + logistic regression | 0.8880 | 0.8880 | ~5 s |
| Word2Vec CBOW mean + logistic regression | 0.8821 | 0.8819 | ~5 min |

The TF-IDF linear baseline and the LSTM are statistically tied: the gap is
3 test examples out of 7,600 (well within the ±0.3 percentage-point standard
error), while the linear model trains in seconds. The LSTM's value here is
that it is a complete, correctly evaluated neural pipeline — not that it
beats sparse features on a 120k-example dataset. Training Word2Vec on the
training split only and averaging vectors loses word order and clearly trails
both sparse representations and the sequence model. A logical next step would
be initializing the embedding layer from GloVe (the loader already exists) or
fine-tuning a pretrained transformer.

LSTM per-class scores (test):

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| World | 0.964 | 0.857 | 0.907 |
| Sports | 0.952 | 0.986 | 0.968 |
| Business | 0.861 | 0.891 | 0.875 |
| Sci/Tech | 0.872 | 0.907 | 0.889 |

Training stopped after 4 epochs (early stopping on `val_loss`, patience 3);
the best validation loss was at epoch 1 (`val_accuracy` 0.914), so the saved
model is the epoch-1 checkpoint. Train accuracy reached 0.958 by epoch 4 while
validation accuracy declined to 0.906 — the model overfits quickly, which is
why early stopping matters here. The remaining errors are concentrated between
Business and Sci/Tech, and between World and Business.

## Reproduce

```bash
# tests
python -m unittest discover -s tests -v

# train and evaluate the LSTM (writes artifacts/rnn_ag_news.keras + test_metrics.json)
jupyter nbconvert --to notebook --execute --inplace notebooks/05_rnn_classification.ipynb

# classical baselines
jupyter nbconvert --to notebook --execute --inplace notebooks/06_baseline_comparison.ipynb
```

## Demo

```bash
streamlit run app/streamlit_app.py
```

## Deployment

The Streamlit demo deploys from the `dev` branch on Streamlit Community
Cloud.

- Set the app's Python version to **3.11** in the Cloud dashboard under
  *Advanced settings*. Community Cloud ignores `runtime.txt`, and
  `tensorflow==2.16.1` has no wheels for Python 3.13/3.14 (the current
  default), so dependency installation fails there. Python 3.11 is also
  required because `gensim==4.3.2` has no cp312 wheels.
- `artifacts/rnn_ag_news.keras` is committed (artifacts are otherwise
  gitignored) so the deployed app can load the trained model without
  retraining.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers text cleaning (including dataset-specific artifacts),
tokenization helpers, all text representations, GloVe parsing, baseline
scoring, model construction, checkpoint saving, and metric calculation.

## Known limitations

- The official AG News splits contain a small amount of duplication
  (~874 repeated training texts and ~94 exact train/test overlaps). Rows are
  not deduplicated, so test scores may be marginally optimistic.
- The classifier is a word-level LSTM trained from scratch; no pretrained
  transformer is included.
- GloVe embeddings are supported for representation experiments but are not
  used to initialize the classifier's embedding layer.
- Training is CPU-friendly but takes roughly 4-5 minutes per epoch on a
  laptop CPU (the saved run stopped after 4 epochs).
