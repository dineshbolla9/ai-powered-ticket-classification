"""Command line: ticketclf download | prepare | train | predict."""

from __future__ import annotations

import argparse
import json
import os
import sys

from ticketclf.logging_setup import configure_logging


def main(argv: list[str] | None = None) -> int:
    configure_logging(os.getenv("TICKETCLF_LOG_LEVEL", "INFO"), os.getenv("TICKETCLF_LOG_FORMAT", "json"))
    from ticketclf.config import Settings

    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="ticketclf", description="AI ticket classification (decision support)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download the dataset (checksum verified)")
    p = sub.add_parser("prepare", help="clean, de-duplicate and split the data")
    p.add_argument("--sample", type=int, help="use a random sample (for quick experiments)")
    t = sub.add_parser("train", help="train, compare and select models")
    t.add_argument("--no-transformer", action="store_true", help="skip the sentence-embedding model (no PyTorch needed)")
    t.add_argument("--no-mlflow", action="store_true")
    pr = sub.add_parser("predict", help="classify a ticket text")
    pr.add_argument("text")
    args = parser.parse_args(argv)

    if args.command == "download":
        from ticketclf.data import download

        print(download(settings.raw_csv))
    elif args.command == "prepare":
        from ticketclf.data import prepare

        report = prepare(settings.raw_csv, settings.processed_dir, sample=args.sample).report
        print(json.dumps({k: v for k, v in report.items() if k != "distribution"}, indent=2))
    elif args.command == "train":
        from ticketclf.data import load_splits
        from ticketclf.train import train_all

        meta = train_all(settings, load_splits(settings.processed_dir), include_transformer=not args.no_transformer, track_mlflow=not args.no_mlflow)
        print(json.dumps({t: {"model": s["model"], **{k: round(v, 4) for k, v in s["test"].items()}} for t, s in meta["summary"].items()}, indent=2))
        print("model version", meta["version"])
    elif args.command == "predict":
        from ticketclf.service import Predictor

        print(json.dumps(Predictor.load(settings.models_dir).predict_one(args.text), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
