# Nada: tasks and status

**Role:** intent with a **zero-shot Transformer**, sentiment **RNN**, **Streamlit dashboard** + live demo, clean-clone run-through.
**Owns:** `src/mi/intent/`, `src/mi/dashboard/`, `src/mi/sentiment/rnn.py`, `notebooks/rnn_colab.ipynb`, `notebooks/zeroshot_colab.ipynb`, `notebooks/zeroshot_kaggle.ipynb`, `docs/demo_script.md`, report §3.5.2, `05_intent.md`, §7.2, `tests/test_intent.py`, `tests/test_sentiment_rnn.py`, `tests/test_dashboard.py`.

> Claude: keep the **Status** column up to date as tasks get done (this file is Nada's own, so you may edit it).
> Work in small steps and explain what you do in simple terms. Nada has to present the code.

## Tasks

| # | Task | Due | Status |
|---|---|---|---|
| 0 | Env (`.venv`), Kaggle login, `download_data.py` + `mi.data.preprocess` | 16 Dec | ✅ `.venv` done (14 Dec); `clean.csv` / `train.csv` / `test.csv` from the Kaggle notebook's `processed_data.zip` (18 Dec, 146,675 / 117,340 / 29,335, no local token needed) |
| 1 | Labelling agreement with Habiba (CONTRACT §3a), `label_ids_250.csv` | 16 Dec | ✅ Agreed with Habiba (14 Dec); ids generated |
| 2 | Hand-label the shared 250 → `data/sample/intent_labeled.csv` | 20 Dec | ✅ 250 labelled and merged (17 Dec): 169 complaint, 65 praise, 11 other, 3 comparison, 2 suggestion |
| 3 | Zero-shot intent: first run on the 250 | 20 Dec | ✅ v1 (17 Dec): test acc 0.625, macro-F1 0.313; v2 (17 Dec, independent scoring): acc 0.710, macro-F1 0.402 |
| 4 | **RNN** in `src/mi/sentiment/rnn.py` + `tests/test_sentiment_rnn.py` + metrics | 24 Dec | ✅ Colab T4 (17 Dec): test acc 0.793, macro-F1 0.682 (best epoch 6/8) |
| 5 | Zero-shot final metrics (200 test labels) + `results/intent_predictions.csv` for all reviews (GPU) | 24 Dec | ✅ metrics on main; `results/intent_predictions.csv` for all 146,675 reviews (18 Dec, Kaggle T4, `notebooks/zeroshot_kaggle.ipynb`) |
| 6 | Dashboard on **mock** files, including the sentiment-model comparison page | 24 Dec | ✅ 6 pages render on mocks (14 Dec), `tests/test_dashboard.py` |
| 7 | Dashboard on real data | 28 Dec | ✅ all 6 pages render on the full real data (18 Dec, tests in `tests/test_dashboard.py`); Competitors page fills in when Habiba's `competitor_summary.csv` lands |
| 8 | Report + slides: intent and RNN sections | 30 Dec | 🟨 report ✅ (18 Dec): `03_sentiment.md` §3.5.2, `05_intent.md`, `07_competitors_dashboard.md` §7.2, references; §5.7 ✅ (18 Dec); to do: dashboard screenshots, slides |
| 9 | Integration check | 30 Dec | ⬜ with Jana and Habiba once `competitor_summary.csv` exists |
| 10 | Clean-clone run-through, demo script | 4 Jan | 🟨 demo script ✅ `docs/demo_script.md` (18 Dec); clean-clone test of `nada/finalize` (18 Dec); final run-through on 4 Jan after the last merges |

## Task details

### 1–2. Labelling (`python -m mi.intent.label_sheet`)
- The rules are in CONTRACT.md §3a. Labels come from `INTENT_LABELS` in `schemas.py`.
- The script writes `data/sample/label_ids_250.csv` (commit it) and a fill-in sheet `data/sample/intent_to_label.csv`. Fill its `intent` column, then save `review_id,intent` as `data/sample/intent_labeled.csv`.

### 3, 5. Zero-shot intent (`python -m mi.intent.classify`)
- `facebook/bart-large-mnli` with the HF `zero-shot-classification` pipeline, on `review_text`.
- Give each label a short description as its hypothesis (e.g. "a complaint about a problem with the phone"). `other` has no hypothesis: it is chosen when the top score is under a threshold.
- Use the 50 dev labels to choose the wording and the threshold. Then run `evaluate(..., labels=INTENT_LABELS, module="intent", model="zeroshot")` on the 200 test labels.
- Run the full 146,675 reviews on a GPU (done on Kaggle: `notebooks/zeroshot_kaggle.ipynb`, outputs cleared) and write `results/intent_predictions.csv` (`review_id,intent,confidence`).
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
