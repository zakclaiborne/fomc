# Prize Predictions

Robust training and prediction pipeline for Prize Picks data, with guardrails
for filtering NBA games after 6:30.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Train

```bash
python3 -m prize_predictions.cli train \
  --train-csv data/train.csv \
  --target-col target \
  --output-dir models/nba_after_630 \
  --sport-col league \
  --sport-values NBA \
  --start-time-col game_time \
  --min-start-time 18:30
```

Shortcut for NBA after 6:30:

```bash
python3 -m prize_predictions.cli train \
  --train-csv data/train.csv \
  --target-col target \
  --output-dir models/nba_after_630 \
  --sport-col league \
  --start-time-col game_time \
  --nba-after-630
```

## Predict

```bash
python3 -m prize_predictions.cli predict \
  --model-dir models/nba_after_630 \
  --input-csv data/today.csv \
  --output-csv outputs/predictions.csv \
  --id-column game_id
```

By default, prediction reuses the training filters from metadata. To override
filters or disable them, pass filter arguments or use:

```bash
python3 -m prize_predictions.cli predict \
  --model-dir models/nba_after_630 \
  --input-csv data/today.csv \
  --output-csv outputs/predictions.csv \
  --ignore-training-filters
```

## Time parsing notes

The filter accepts:

- 24h time: `18:30`
- 12h time: `6:30 PM`
- HHMM: `1830`
- numeric hours or minutes (e.g., `18.5` or `1110`)
- full datetimes (date + time)

If your time column is strict, pass `--time-format` to enforce parsing.
Use `--timezone` if your time data needs normalization.

## Output metadata

Training outputs `metadata.json` with:

- filter configuration and summary
- cross-validation metrics and selected model
- holdout metrics (when enough rows exist)
- warnings for dropped or malformed rows
