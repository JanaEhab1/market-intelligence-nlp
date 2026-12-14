# Jana: tasks and status

**Role:** data owner (the team's blocker), **sentiment** models, **keywords**, final report, submission.
**Owns:** `src/mi/data/`, `src/mi/sentiment/`, `src/mi/keywords/`, `notebooks/jana_*`, `tests/test_data.py`, `tests/test_sentiment.py`, `tests/test_keywords.py`.
**Also:** approves Habiba's and Nada's Pull Requests (she is the required reviewer via `.github/CODEOWNERS`).

> Claude: keep the **Status** column up to date as tasks get done (this file is Jana's own, so you may edit it).
> Work in small steps, explain what you do in simple terms, and let Jana run and understand the code; she has to present it.

## Tasks

| # | Task | Due | Status |
|---|---|---|---|
| 1 | Download data (Kaggle API), clean, stratified split, `sample.csv` | 16 Dec | ✅ Done (13 Dec): 146,675 reviews; the train/test leak from copied reviews is fixed |
| 2 | EDA notebook `notebooks/jana_eda.ipynb` (class balance, review length, reviews per brand, rating per brand) | 16 Dec | ⬜ |
| 3 | **BiLSTM baseline** in `src/mi/sentiment/lstm.py` + metrics | 20 Dec | ✅ Trained (13 Dec): test acc 0.804, macro-F1 0.691 (neutral F1 0.37); 41 min on CPU. PR pending |
| 4 | **DistilBERT** fine-tune in `src/mi/sentiment/transformer.py` (Colab GPU) + metrics | 24 Dec | ⬜ |
| 5 | `results/sentiment_predictions.csv` for **all** of `clean.csv`, using the better model | 24 Dec | ⬜ |
| 6 | **Keywords** per brand × sentiment in `src/mi/keywords/extract.py` → `results/keywords.json` | 24 Dec | ⬜ |
| 7 | Report sections: intro, dataset & cleaning, sentiment, keywords | 28 Dec | ⬜ |
| 8 | Integration check with Habiba & Nada | 30 Dec | ⬜ |
| 9 | Merge the final report in `docs/` | 4 Jan | ⬜ |
| 10 | Rehearse, freeze `main`, **submit** | 6–7 Jan | ⬜ |

**Nobody waits on Jana now.** `sample.csv` is on `main`. By **24 Dec**, Habiba's competitor analysis needs task 5 (sentiment predictions), and Nada's dashboard needs task 6 (keywords).

## Task details

### 3. BiLSTM baseline (`python -m mi.sentiment.lstm`)
- **Setup.** The deep-learning libraries aren't installed yet. Run `.venv\Scripts\python.exe -m pip install -r requirements.txt` first. It's a large download.
- **Input.** `train.csv` / `test.csv`, using the `review_clean` text and the `sentiment_label` target (labels from `SENTIMENT_LABELS` in `schemas.py`).
- **Model.** PyTorch: tokenise, build the vocabulary from train only (`build_vocab`), then pad/truncate to ~200 tokens, then embedding → BiLSTM → linear layer over 3 classes.
- **Validation.** Hold out a validation split from **train** (not test) for early stopping.
- **Class imbalance.** Use class weights in the loss, because neutral is only 9%.
- **Evaluate.** `evaluate(y_true, y_pred, labels=SENTIMENT_LABELS, module="sentiment", model="bilstm")` writes `results/metrics_sentiment_bilstm.json` and `reports/figures/cm_sentiment_bilstm.png`.
- **Save.** Save the weights to `models/sentiment_bilstm.pt` (git-ignored).
- **Speed.** It must run on a laptop CPU in reasonable time. Develop on a subset first, and set the random seeds.
- **Tests.** Add `tests/test_sentiment.py`. It should check `build_vocab` and `predict` output shapes on a few tiny hand-written texts.

### 4–5. DistilBERT (`python -m mi.sentiment.transformer`)
- **Model.** `distilbert-base-uncased`, fine-tuned on `review_text`, max length ~256, 1–2 epochs. A 50k-row subset of train is fine. Run it on Google Colab with a GPU.
- **Evaluate.** Use the same `evaluate()` with `model="distilbert"`, on the **full** test set, so it's comparable with the BiLSTM.
- **Predictions.** Write `results/sentiment_predictions.csv` with the columns `review_id, model, sentiment, confidence`, for every row of `clean.csv`.
- **Report.** Compare it against the BiLSTM: accuracy, macro-F1, both confusion matrices, and the errors on the neutral class.

### 6. Keywords (`python -m mi.keywords.extract`)
- **Methods.** KeyBERT as the main method, with TF-IDF as the baseline.
- **Output.** For each brand, the top ~15 keywords from its positive reviews and from its negative reviews. The format, `{"<brand>": {"positive": [[kw, score], ...], "negative": [...]}}`, is defined in `keywords/extract.py`.
- **Scale.** Sample per brand (e.g. up to 2,000 reviews) to keep it fast.

## Git workflow for Jana
- Use one branch per task: `jana/sentiment-bilstm`, `jana/distilbert`, `jana/keywords`, `jana/eda`.
- When a task is done, run the tests, push, open a PR to `main`, then merge it. As the owner, Jana can merge without an approval: on GitHub, tick "bypass rules".
- Before starting a task: `git checkout main && git pull`, then create the new branch from there.
