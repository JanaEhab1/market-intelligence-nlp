# Nada: tasks and status

**Role:** intent with a **zero-shot Transformer**, sentiment **RNN**, **Streamlit dashboard** + live demo, clean-clone run-through.
**Owns:** `src/mi/intent/`, `src/mi/dashboard/`, `src/mi/sentiment/rnn.py`, `notebooks/rnn_colab.ipynb`, `notebooks/zeroshot_colab.ipynb`, `tests/test_intent.py`, `tests/test_sentiment_rnn.py`, `tests/test_dashboard.py`.

> Claude: keep the **Status** column up to date as tasks get done (this file is Nada's own, so you may edit it).
> Work in small steps and explain what you do in simple terms. Nada has to present the code.

## Tasks

| # | Task | Due | Status |
|---|---|---|---|
| 0 | Env (`.venv`), Kaggle login, `download_data.py` + `mi.data.preprocess` | 16 Dec | 🟨 `.venv` done (14 Dec); data still to download (needed only for local runs; Colab downloads its own) |
| 1 | Labelling agreement with Habiba (CONTRACT §3a), `label_ids_250.csv` | 16 Dec | ✅ Agreed with Habiba (14 Dec); ids generated |
| 2 | Hand-label the shared 250 → `data/sample/intent_labeled.csv` | 20 Dec | ✅ 250 labelled (17 Dec): 169 complaint, 65 praise, 11 other, 3 comparison, 2 suggestion; not committed yet |
| 3 | Zero-shot intent: first run on the 250 | 20 Dec | 🟨 code done + tested (14 Dec); run `--eval` once the labels exist |
| 4 | **RNN** in `src/mi/sentiment/rnn.py` + `tests/test_sentiment_rnn.py` + metrics | 24 Dec | 🟨 code + tests done (14 Dec); full run on Colab: `notebooks/rnn_colab.ipynb` |
| 5 | Zero-shot final metrics (200 test labels) + `results/intent_predictions.csv` for all reviews (Colab GPU) | 24 Dec | 🟨 code done; run `notebooks/zeroshot_colab.ipynb` |
| 6 | Dashboard on **mock** files, including the sentiment-model comparison page | 24 Dec | ✅ 6 pages render on mocks (14 Dec), `tests/test_dashboard.py` |
| 7 | Dashboard on real data | 28 Dec | ⬜ |
| 8 | Report + slides: intent and RNN sections | 30 Dec | ⬜ |
| 9 | Integration check | 30 Dec | ⬜ |
| 10 | Clean-clone run-through, demo script | 4 Jan | ⬜ |

## Task details

### 1–2. Labelling (`python -m mi.intent.label_sheet`)
- The rules are in CONTRACT.md §3a. Labels come from `INTENT_LABELS` in `schemas.py`.
- The script writes `data/sample/label_ids_250.csv` (commit it) and a fill-in sheet `data/sample/intent_to_label.csv`. Fill its `intent` column, then save `review_id,intent` as `data/sample/intent_labeled.csv`.

### 3, 5. Zero-shot intent (`python -m mi.intent.classify`)
- `facebook/bart-large-mnli` with the HF `zero-shot-classification` pipeline, on `review_text`.
- Give each label a short description as its hypothesis (e.g. "a complaint about a problem with the phone"). `other` has no hypothesis: it is chosen when the top score is under a threshold.
- Use the 50 dev labels to choose the wording and the threshold. Then run `evaluate(..., labels=INTENT_LABELS, module="intent", model="zeroshot")` on the 200 test labels.
- Run the full 146,675 reviews on Colab GPU (`notebooks/zeroshot_colab.ipynb`, outputs cleared) and write `results/intent_predictions.csv` (`review_id,intent,confidence`).
- Cite BART (Lewis et al., 2020), MultiNLI (Williams et al., 2018), zero-shot classification via NLI (Yin et al., 2019) and the HF model card.

### 4. RNN (`python -m mi.sentiment.rnn`)
- Write your own code; don't import or copy `lstm.py`.
- Tokens are words plus `!` and `?`; other punctuation is dropped, and the text is lower-cased.
- Build the vocabulary from train only (`<pad>`=0, `<unk>`=1). Pad/truncate to 200 tokens. The model is embedding(128) → `nn.RNN`(128) → masked mean-pool → dropout → linear(3).
- Train with a 10% stratified validation split from train, class weights, Adam 1e-3, gradient clipping 1.0, and early stopping on val macro-F1. Seed 42. Use the `--subset N` flag for quick runs.
- Evaluate on the **full** test set with `evaluate(..., module="sentiment", model="rnn")`. Save to `models/sentiment_rnn.pt`.

### 6–7. Dashboard (`streamlit run src/mi/dashboard/app.py`)
- `python -m mi.dashboard.mock` builds mock `results/mock/` files from `sample.csv` in the `RESULT_FILES` formats.
- The pages are Overview, Brand view, Competitors, Intent, **Sentiment models** (RNN/LSTM/GRU/HMM table + confusion matrices) and Try it.
- It reads only `results/` (+ `clean.csv`). It never imports other members' code.

## Git workflow for Nada
- Use one branch per task: `nada/intent-labels`, `nada/rnn`, `nada/zero-shot`, `nada/dashboard-mocks`. There is no plain `nada` branch: git can't have both `nada` and `nada/...`.
- Before starting a task: `git checkout main && git pull`, then `git checkout -b nada/<task>`.
- Push, open a PR to `main`, and Jana approves it.
