"""Regenerate tests/fixtures/synthetic_tickets.csv (MIT-licensed synthetic data, see src/ticketclf/synthetic.py)."""

from pathlib import Path

from ticketclf.synthetic import write

if __name__ == "__main__":
    out = write(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_tickets.csv")
    print(f"wrote {out}")
