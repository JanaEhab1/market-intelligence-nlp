# CLAUDE.md: Market Intelligence NLP (course Project 23)

A university NLP project by **Jana, Habiba and Nada**. **Deadline: 7 January 2027.** It analyses Amazon reviews of unlocked mobile phones for market insights: sentiment, topics, keywords, intent/pain points, and competitor comparison, shown in a Streamlit dashboard.

## Who am I working with? Read their task file first
- Find the person from the git branch prefix (`git branch --show-current`): `jana/…` means Jana, `habiba/…` means Habiba, `nada/…` means Nada. If you're on `main` or it's unclear, ask.
- Then read **`docs/members/<name>.md`** (e.g. `docs/members/jana.md`) before doing anything. It lists their tasks, deadlines and current status.
- **`CONTRACT.md` is binding.** It sets who owns which folders, the data contract, the `results/` hand-off formats, the git rules and the timeline. Never break it without the user agreeing.

## Course requirements (graded)
- Use **all** of RNN, LSTM, GRU, HMM and Transformer in the project (TA, 14 Dec). Each member owns two (CONTRACT.md §1).
- Use a real dataset with a train/test split.
- Evaluate with accuracy, a confusion matrix, etc.
- Marks cover implementation, testing, documentation and the presentation.
- **Plagiarism means zero marks.** Write original code and explanations, and cite every dataset, paper, pre-trained model and tutorial used. Don't paste large chunks from tutorials.

## Hard rules
- **Edit only the current member's folders** (see CONTRACT.md §1). The shared files are `src/mi/common/`, `configs/`, `requirements.txt`, `README.md`, `CONTRACT.md` and `pyproject.toml`: tell the user, and their teammates must be told before these change.
- **Never re-clean or re-split the data.** Use `data/processed/train.csv` and `test.csv` (or `data/sample/sample.csv`). Column names are in `src/mi/common/schemas.py`.
- **Modules never import each other.** They exchange results only through files in `results/`, in the formats from `RESULT_FILES` in `schemas.py`, keyed by `review_id`.
- **Evaluate every model with `mi.common.evaluation.evaluate()`**, so the metrics JSON files and confusion matrices are consistent.
- **Paths and settings come from `configs/config.yaml`** via `mi.common.path()` / `load_config()`. Never hard-code them.
- **Never commit** data, model weights or Kaggle tokens. **Never push to `main`.** Work on the member's branch, then open a PR. Jana approves PRs from Habiba and Nada.
- Commit messages use the form `module: what changed`. Clear notebook outputs before committing. Notebooks are named by topic only (e.g. `eda.ipynb`), never with a person's name.

## Environment (Windows)
- Use the project venv: `.venv\Scripts\python.exe`, or activate it first. On Jana's laptop, a bare `python` is the MSYS2 one (`C:\msys64`), which can't install the ML libraries, so don't use it.
- `pip install -e .` makes `import mi` work. Run the tests with `.venv\Scripts\python.exe -m pytest -q`.
- Run each stage as `python -m mi.<module>.<file>`, for example `python -m mi.sentiment.lstm`.
- Heavy training (e.g. the optional DistilBERT) runs on Google Colab with a GPU. Everything else runs locally.

## Data facts (after cleaning, see CONTRACT.md §2)
- 146,675 unique reviews from 22 brands. Train 117,340 / test 29,335, stratified 80/20, seed 42.
- The labels come from the stars: 1–2 negative, 3 neutral, 4–5 positive. The split is imbalanced: ~64% positive, 27% negative, 9% neutral. Report **macro-F1** alongside accuracy.
- Reviews have a median of 25 words; the 95th percentile is ~180 words.

## Labelling agreement (Nada & Habiba, CONTRACT.md §3a)
- Intent labels: `complaint, praise, suggestion, comparison, other`. Aspect labels: `battery, camera, screen, price, performance, delivery_seller, durability, other`. Both are in `schemas.py` (`INTENT_LABELS`, `ASPECT_LABELS`); never spell them differently.
- Both hand-label the **same 250 reviews** (`sample.csv.sample(n=250, random_state=42)`, ids in `data/sample/label_ids_250.csv`), in two separate files: `intent_labeled.csv` (Nada) and `aspects_labeled.csv` (Habiba).
- One label per review, the **dominant** one. A balanced praise/complaint mix is `complaint`; no dominant aspect is `other`.
- Of the 250, **50 are dev** (to pick prompts/thresholds) and **200 are test** (final metrics only), split with seed 42.
- The zero-shot intent model is `facebook/bart-large-mnli`. Evaluate locally on the 250; run it on all reviews on Colab GPU.
- Git can't have both a `nada` branch and `nada/<task>` branches, so the member branches use the `nada/<task>` form only.
