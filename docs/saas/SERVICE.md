# Verenta Ticket Triage (multi-tenant web product)

**Readiness stage: Development.** The product runs end to end locally and in Docker and is covered by
automated tests, but it has not been deployed, load-tested, penetration-tested or used by customers. See
[What is not done yet](#what-is-not-done-yet).

The research pipeline in this repository trains one model on a public, non-commercially licensed dataset.
That model **cannot be used commercially** (CC BY-NC 4.0). The web product therefore contains no
pre-trained model: **each organisation trains its own models on its own, authorised ticket history**.

## What a customer can do

1. Create an account (email verification required) and an organisation; invite colleagues by email with a
   role: owner, admin, analyst or viewer.
2. Create a workspace per support team or ticket system.
3. Upload **labelled history**, past tickets with the queue and priority they ended up with (CSV or Excel).
   The service suggests which column holds each field from the column names; a person confirms the mapping
   after checking a preview and the label counts. The original file is stored unchanged (read-only, with a
   SHA-256 fingerprint).
4. **Train a model version.** Training runs in the background on every confirmed labelled file plus every
   ticket a person has confirmed. Before training it reports every row it leaves out and why: missing
   labels, text too short, exact duplicates, duplicates with conflicting labels, and classes with fewer
   than 10 examples. It needs at least 100 usable tickets and two classes per target.
5. **Read the evaluation, then decide.** Each version reports, on held-out test tickets it never saw:
   accuracy, macro precision / recall / F1, per-class scores, a confusion matrix, calibration error and
   latency, next to a baseline that always predicts the most common class. A version that does not beat
   the baseline is flagged. Only an admin can activate a version; activation is a separate, audited step.
6. **Classify tickets** from the browser form, through the API with an organisation API key, or as a CSV
   batch. Rows with empty text are skipped and counted, never silently dropped. Tickets that arrive while
   no model is active are stored and classified when one is activated.
7. **Review.** Every suggestion has a confidence, the words that drove it, similar earlier tickets and a
   review decision. Tickets go to the review queue when confidence is below the version's threshold, when
   the predicted priority is high, when the queue is sensitive, or when the text mentions security. People
   confirm or correct the queue and priority; confirmed tickets become training data for the next version.
8. **Insights and export.** Tickets per day and per queue, the review queue size, and how often reviewers
   kept each version's suggestion. Export every ticket, prediction and decision as CSV.
9. Set the accuracy targets that decide the review threshold, a retention period for original files, and
   delete workspaces, organisations or their own account.

**Nothing is ever sent to the person who raised the ticket.** The product suggests; people decide.

## How the review threshold is chosen

For each target (queue, priority) the training data is split into train, validation and test sets, with
near-duplicate tickets kept in the same set so the test score is not inflated. The model type and
regularisation are chosen on validation macro F1. On the validation set, the threshold is the lowest
confidence at which suggestions above it reached the workspace's accuracy target (85 % queue, 75 %
priority by default). If no threshold reaches the target, every suggestion for that target is sent to
review, and the report says so. The test set is used once, to report the numbers above.

## Architecture

```
browser ──> Next.js (web/) ── /api/* proxied ──> FastAPI (ticketclf.triage) ──> PostgreSQL
                                                   │                            accounts, organisations,
                                                   │                            roles, API keys, audit log,
                                                   │                            workspaces, datasets,
                                                   │                            model versions, tickets, jobs
                                                   └─ worker thread ──> per-workspace files:
                                                      training,            uploads/ (originals)
                                                      batch classification models/ (joblib bundles)
```

- Accounts, organisations, roles, API keys and the audit log come from `packages/saas-core`, copied from
  the Verenta Incident Insight repository so this product builds and deploys on its own
  (`packages/saas-core/VENDORED.md`).
- Background jobs use a PostgreSQL queue (`SELECT … FOR UPDATE SKIP LOCKED`), so no extra broker is needed.
- Models: TF-IDF + logistic regression, the best classic model in the research comparison (see the
  repository README). Contact details in ticket text are masked before training and prediction.

## Running it

Docker (web on http://localhost:3100, e-mail inbox on http://localhost:8026):

```bash
cp .env.example .env        # then set POSTGRES_PASSWORD and APP_SECRET_KEY (openssl rand -hex 32)
docker compose --profile service up --build
```

Without Docker (Python 3.13, Node 24, a PostgreSQL database and an SMTP catcher such as MailHog):

```bash
pip install -r requirements-dev.txt -r requirements-service.txt -e .
APP_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:55433/triage scripts/dev_service.sh   # API on :8100
API_INTERNAL_URL=http://127.0.0.1:8100 npm --prefix web run dev -- --port 3100
```

Production deployment (HTTPS, backups, restore): [DEPLOY.md](DEPLOY.md). The API is documented at `/api/docs` while `APP_ENV=development`. Configuration is listed in `.env.example`.

## Tests

`pytest tests packages/saas-core/tests` includes API tests on a real PostgreSQL database: the full
upload → map → train → activate → classify → review flow, batch classification with skipped rows, status
filters, rejection of too little data, cross-organisation access (404, mutation-checked), roles and API
keys, upload validation, CSV formula neutralisation, retention and deletion. CI runs them with a
PostgreSQL service (a missing database fails the build instead of skipping), checks that the Alembic
migrations match the models and downgrade cleanly, lints and builds the web app, audits Python and npm
dependencies, and builds the images.

`tests/e2e` drives the real web app in Chromium (Playwright): sign-up with e-mail verification, sign-in,
organisation and workspace, upload and mapping, training, evaluation, activation, adding and reviewing a
ticket, CSV export, insights and workspace deletion, failing on any JavaScript error in the page. CI runs
it against the full Docker stack. Locally: `E2E_BASE_URL=http://localhost:3100 E2E_MAILHOG_URL=http://localhost:8026 pytest tests/e2e`.

## What is not done yet

- Not deployed anywhere; no public URL. A production setup is ready and rehearsed ([DEPLOY.md](DEPLOY.md)); hosting needs the owner's approval and may cost money.
- No billing. Plans and prices have not been decided.
- No integrations with ticketing tools (Zendesk, Jira Service Management, ServiceNow, Freshdesk). Tickets
  arrive by form, CSV or the REST API.
- English text only has been evaluated. Other languages may work but have not been measured.
- Training runs in the API process's worker thread and is capped at 100,000 tickets; large customers would
  need a separate worker.
- Model quality depends entirely on the customer's labels. On the 920-ticket synthetic sample used in the
  tests, queue macro F1 is about 0.34 and the priority model does not beat the baseline: such a model
  sends nearly everything to review, which the product reports instead of hiding.
- See [SECURITY.md](SECURITY.md) for security gaps.
