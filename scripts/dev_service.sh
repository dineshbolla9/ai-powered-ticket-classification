#!/usr/bin/env bash
# Run the Ticket Triage API locally against a development PostgreSQL and MailHog.
# Development only: a random secret is generated on every start. Set APP_DATABASE_URL to your own local
# database (for example the compose `db` service, published on 127.0.0.1:55433).
set -euo pipefail
cd "$(dirname "$0")/.."
export APP_ENV=development
export APP_DATABASE_URL="${APP_DATABASE_URL:?set APP_DATABASE_URL, e.g. postgresql+psycopg://triage:YOUR_PASSWORD@localhost:55433/triage}"
export APP_SECRET_KEY="${APP_SECRET_KEY:-$(openssl rand -hex 32)}"
export APP_BASE_URL="${APP_BASE_URL:-http://localhost:3100}"
export APP_SMTP_HOST="${APP_SMTP_HOST:-localhost}" APP_SMTP_PORT="${APP_SMTP_PORT:-1025}"
export APP_COOKIE_SECURE=false
export APP_TRUSTED_PROXY=true   # requests arrive through the Next.js server, which sets X-Forwarded-For
export TT_DATA_DIR="${TT_DATA_DIR:-data/tenants}"
.venv/bin/alembic upgrade head
exec .venv/bin/uvicorn ticketclf.triage.main:app --host 127.0.0.1 --port "${PORT:-8100}"
