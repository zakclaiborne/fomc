from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from .pipeline import FilterConfig, TrainingConfig, predict_from_csv, train_and_save

LOGGER = logging.getLogger(__name__)


def _split_csv(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sport-col",
        help="Column name for the sport/league (e.g., sport, league).",
    )
    parser.add_argument(
        "--sport-values",
        help="Comma-separated sport values to keep (e.g., NBA).",
    )
    parser.add_argument(
        "--start-time-col",
        help="Column name containing game start time.",
    )
    parser.add_argument(
        "--min-start-time",
        help="Earliest start time to keep (e.g., 18:30 or 6:30 PM).",
    )
    parser.add_argument(
        "--time-format",
        help="Optional strptime format for parsing start time values.",
    )
    parser.add_argument(
        "--timezone",
        help="Optional timezone name for start time normalization.",
    )
    parser.add_argument(
        "--nba-after-630",
        action="store_true",
        help="Shortcut for sport=NBA and min start time 18:30.",
    )


def _resolve_filter_config(args: argparse.Namespace) -> Optional[FilterConfig]:
    sport_values = _split_csv(args.sport_values)
    min_time = args.min_start_time

    if args.nba_after_630:
        if not sport_values:
            sport_values = ["NBA"]
        if min_time is None:
            min_time = "18:30"

    if args.sport_col and not sport_values:
        raise ValueError("Sport column provided without sport values.")
    if sport_values and not args.sport_col:
        raise ValueError("Sport values provided without a sport column.")
    if args.start_time_col and not min_time:
        raise ValueError("Start time column provided without min start time.")
    if min_time and not args.start_time_col:
        raise ValueError("Min start time provided without start time column.")

    if not sport_values and not min_time:
        return None

    return FilterConfig(
        sport_column=args.sport_col,
        sport_values=sport_values if sport_values else None,
        start_time_column=args.start_time_col,
        earliest_start_time=min_time,
        time_format=args.time_format,
        timezone=args.timezone,
    )


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prize Predictions CLI for training and inference."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Train a model and save artifacts."
    )
    train_parser.add_argument("--train-csv", required=True, help="Training CSV file.")
    train_parser.add_argument("--target-col", required=True, help="Target column.")
    train_parser.add_argument(
        "--drop-cols", default="", help="Comma-separated columns to drop."
    )
    train_parser.add_argument(
        "--problem-type",
        choices=["classification", "regression"],
        help="Force classification or regression.",
    )
    train_parser.add_argument(
        "--output-dir", required=True, help="Directory to write model artifacts."
    )
    train_parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed."
    )
    train_parser.add_argument(
        "--test-size", type=float, default=0.2, help="Holdout fraction."
    )
    train_parser.add_argument(
        "--min-rows-for-holdout",
        type=int,
        default=50,
        help="Minimum rows for a holdout split.",
    )
    train_parser.add_argument(
        "--max-cv-splits",
        type=int,
        default=5,
        help="Maximum cross-validation splits.",
    )
    train_parser.add_argument(
        "--log-level", default="INFO", help="Logging level."
    )
    _add_filter_args(train_parser)

    predict_parser = subparsers.add_parser(
        "predict", help="Generate predictions for a CSV."
    )
    predict_parser.add_argument(
        "--model-dir", required=True, help="Directory with model artifacts."
    )
    predict_parser.add_argument(
        "--input-csv", required=True, help="CSV file to score."
    )
    predict_parser.add_argument(
        "--output-csv", required=True, help="CSV file to write predictions."
    )
    predict_parser.add_argument(
        "--id-column", help="Optional ID column to include in output."
    )
    predict_parser.add_argument(
        "--include-probabilities",
        action="store_true",
        help="Include class probabilities for classification models.",
    )
    predict_parser.add_argument(
        "--ignore-training-filters",
        action="store_true",
        help="Do not reuse training filters from metadata.",
    )
    predict_parser.add_argument(
        "--log-level", default="INFO", help="Logging level."
    )
    _add_filter_args(predict_parser)

    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    try:
        if args.command == "train":
            filters = _resolve_filter_config(args)
            config = TrainingConfig(
                target_col=args.target_col,
                drop_cols=_split_csv(args.drop_cols),
                problem_type=args.problem_type,
                filters=filters,
                random_state=args.random_state,
                test_size=args.test_size,
                min_rows_for_holdout=args.min_rows_for_holdout,
                max_cv_splits=args.max_cv_splits,
            )
            metadata = train_and_save(args.train_csv, config, args.output_dir)
            print(json.dumps(metadata, indent=2, sort_keys=True))
            return 0

        if args.command == "predict":
            filters = _resolve_filter_config(args)
            result = predict_from_csv(
                model_dir=args.model_dir,
                input_csv=args.input_csv,
                output_csv=args.output_csv,
                id_column=args.id_column,
                include_probabilities=args.include_probabilities,
                filters=filters,
                use_training_filters=not args.ignore_training_filters,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0

        LOGGER.error("Unknown command: %s", args.command)
        return 1
    except Exception as exc:
        LOGGER.exception("Command failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
