# AI-Powered Ticket Classification

[![CI](https://github.com/dineshbolla9/ai-powered-ticket-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/dineshbolla9/ai-powered-ticket-classification/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Try the classifier demo](https://dineshbolla9.github.io/demos/#ticket-classifier)** (runs in your browser, labelled demonstration data) · **[Case study](https://dineshbolla9.github.io/projects/ai-powered-ticket-classification/)** · **[Portfolio](https://dineshbolla9.github.io)**

Suggests a **queue** (10 categories) and a **priority** (low / medium / high) for support tickets from
their subject and body, with a confidence score and a human-review decision for every prediction.

Maintained by **Dinesh Bolla** ([@dineshbolla9](https://github.com/dineshbolla9)).

> **Readiness: development.** This is a reproducible machine-learning pipeline with an API and a review UI.
> It is trained on a **synthetic, non-commercially licensed** dataset, so the results show how the method
> performs on that data, not how it would perform on a real service desk. It must not be used to close or
> answer customer tickets without a person approving them.

![Classifying a ticket: suggested queue and priority, confidence, human-review flag and the words behind the suggestion](docs/screenshots/01_classify_ticket.webp)

## Verenta Ticket Triage: the web product

This repository also contains **Verenta Ticket Triage**, a multi-tenant web product built on the same
method. Because the public dataset is licensed for non-commercial use only, the product ships with **no
pre-trained model**: each organisation uploads its own labelled ticket history, trains its own model
versions, reads their evaluation against a baseline, and decides whether to activate one. New tickets
(browser, CSV batch or REST API) get a suggested queue and priority with evidence and similar tickets;
uncertain, high-priority and security-related tickets go to a review queue, and confirmed decisions become
training data for the next version. Readiness: **development**, not deployed.
See [docs/saas/SERVICE.md](docs/saas/SERVICE.md) and [docs/saas/SECURITY.md](docs/saas/SECURITY.md).

```bash
cp .env.example .env    # set POSTGRES_PASSWORD and APP_SECRET_KEY
docker compose --profile service up --build    # http://localhost:3100
```

To run it on a server with HTTPS and backups, see [docs/saas/DEPLOY.md](docs/saas/DEPLOY.md).

## The business problem

Service desks spend time reading each new ticket to decide which team should handle it and how urgent it
is. Misrouted tickets bounce between teams and miss their targets. A classifier can suggest the team and
priority, **if** it knows when it is unsure and sends those tickets to a person.

## What it does

- **Data preparation**: downloads the dataset with checksum verification; cleans text; removes
  exact and near-duplicate tickets **before** splitting so the same ticket cannot appear in train and
  test; stratified train / validation / test split (11,669 / 2,334 / 2,334 English tickets).
- **Model comparison** on the validation split, with the test split used once at the end:
  keyword rules baseline, TF-IDF + logistic regression, TF-IDF word + character n-grams, complement
  naive Bayes, linear SVM, sentence embeddings (MiniLM) + logistic regression, and a fine-tuned MiniLM
  transformer (`scripts/finetune_transformer.py`).
- **Evaluation**: accuracy, macro and weighted precision / recall / F1, per-class metrics, confusion
  matrices, calibration (ECE), per-ticket-type subgroups, single-ticket latency and batch throughput.
- **Human-review policy**: a confidence threshold chosen on the validation split for a target accuracy
  of auto-suggested tickets (85 % for queue, 75 % for priority). Everything below it goes to a person.
- **Explanations**: the words that pushed each prediction towards its class.
- **Interfaces**: CLI (`ticketclf`), FastAPI (`/predict`, `/predict/batch`, `/model`, `/health`),
  Streamlit review UI, Docker image. Experiments are tracked in MLflow (local).

## Results (test split, English tickets, models selected on validation)

| Target | Selected model | Accuracy | Macro F1 | Majority-class accuracy |
|---|---|---|---|---|
| Queue (10 classes) | TF-IDF + logistic regression | 0.436 | 0.425 | 0.290 |
| Priority (3 classes) | TF-IDF + logistic regression | 0.497 | 0.469 | 0.419 |

Other candidates (full table in `reports/model_comparison.csv`):

| Model | Queue macro F1 | Priority macro F1 |
|---|---|---|
| Keyword rules baseline | 0.163 | 0.365 |
| TF-IDF + linear SVM | 0.396 | 0.460 |
| MiniLM embeddings + logistic regression | 0.320 | 0.398 |
| MiniLM fine-tuned (6 epochs) | 0.321 | 0.457 |

What these numbers mean:

- The models beat the baselines but are **far from reliable enough to route tickets automatically**.
- The fine-tuned transformer did **not** beat TF-IDF on this data. The simpler model was kept.
- Review policy on the test split: for **queue**, 10 % of tickets were confident enough to be suggested
  without review, and 83.8 % of those were correct (target 85 %, not met on test). For **priority**, no
  threshold reached 75 % on validation, so **every priority prediction is sent for review**.
- Single-ticket prediction with the selected model takes about 0.2 ms (p50) on an Apple M-series laptop.

Figures: `reports/figures/` (confusion matrices, coverage versus accuracy).

## Quick start

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -e .
ticketclf download          # fetches the dataset and checks its SHA-256
ticketclf prepare
ticketclf train --no-transformer
ticketclf predict "VPN keeps disconnecting after the latest update"
uvicorn ticketclf.api:app --port 8001        # API, docs at /docs
streamlit run app/streamlit_app.py           # review UI
```

The sentence-embedding and fine-tuning steps need PyTorch: `pip install -r requirements-transformer.txt`
(see `Makefile`). Docker: `docker compose up --build`.

## Testing

`pytest` runs 55 tests: 44 on the committed 920-row sample (text cleaning, leakage-safe splitting, rules
and review policy, training and saved-model round trips, API and CLI) and 11 for the web product's API and
column mapping, which need PostgreSQL (`docker compose --profile service up -d db`, or set
`TEST_DATABASE_ADMIN_URL`; they are skipped locally without it). `pytest packages/saas-core/tests` runs the
27 tests of the shared accounts and organisations package. CI runs all of them against PostgreSQL,
reproduces the full pipeline on the real dataset (classic models), checks the database migrations, runs
`ruff`, `pip-audit` and `npm audit`, builds the web app and the Docker images, and runs browser tests (`tests/e2e`, Playwright) against
the whole product in Docker.

## Data and licences

- Code and synthetic test data: MIT (see `LICENSE`). Data terms: `DATA_LICENSE.md`.
- Data: `customer-support-tickets` by Tobi Bueck, Hugging Face, doi:10.57967/hf/6184, **CC BY-NC 4.0**,
  synthetic tickets. The raw file is not committed.
- Tests: `tests/fixtures/synthetic_tickets.csv` is generated by `src/ticketclf/synthetic.py` and is MIT
  licensed like the code (see `tests/fixtures/NOTICE.md`), so the test-suite carries no non-commercial data.
- Because of the non-commercial licence, models trained on this dataset **must not be used commercially**.
  A commercial version must be trained on each customer's own, authorised ticket history.
  See [docs/data.md](docs/data.md).

## Limitations

- Synthetic training data; accuracy on real tickets is unknown until evaluated on real, labelled history.
- English only (German tickets are excluded from training).
- Labels in the dataset are noisy; priority in particular is subjective.
- Confidence is poorly calibrated (test ECE 0.18 for queue, 0.26 for priority), which is why the review
  threshold is set conservatively.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [roadmap](ROADMAP.md) and the [security policy](SECURITY.md).
