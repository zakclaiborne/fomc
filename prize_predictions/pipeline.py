from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilterConfig:
    sport_column: Optional[str] = None
    sport_values: Optional[List[str]] = None
    start_time_column: Optional[str] = None
    earliest_start_time: Optional[str] = None
    time_format: Optional[str] = None
    timezone: Optional[str] = None


@dataclass(frozen=True)
class TrainingConfig:
    target_col: str
    drop_cols: List[str]
    problem_type: Optional[str]
    filters: Optional[FilterConfig] = None
    random_state: int = 42
    test_size: float = 0.2
    min_rows_for_holdout: int = 50
    max_cv_splits: int = 5


def load_csv(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")
    return df


def _normalize_columns(columns: Iterable[str]) -> List[str]:
    return [str(col).strip() for col in columns if str(col).strip()]


def _normalize_optional_str(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _normalize_filter_values(values: Optional[Iterable[str]]) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_values = values.split(",")
    else:
        raw_values = list(values)
    return [str(val).strip() for val in raw_values if str(val).strip()]


def _filter_config_to_dict(filters: Optional[FilterConfig]) -> Optional[Dict[str, Any]]:
    if filters is None:
        return None
    sport_values = (
        _normalize_filter_values(filters.sport_values)
        if filters.sport_values
        else None
    )
    return {
        "sport_column": _normalize_optional_str(filters.sport_column),
        "sport_values": sport_values if sport_values else None,
        "start_time_column": _normalize_optional_str(filters.start_time_column),
        "earliest_start_time": _normalize_optional_str(filters.earliest_start_time),
        "time_format": _normalize_optional_str(filters.time_format),
        "timezone": _normalize_optional_str(filters.timezone),
    }


def _filter_config_from_metadata(metadata: Dict[str, Any]) -> Optional[FilterConfig]:
    config = metadata.get("filter_config")
    if not config:
        return None
    return FilterConfig(
        sport_column=config.get("sport_column"),
        sport_values=config.get("sport_values"),
        start_time_column=config.get("start_time_column"),
        earliest_start_time=config.get("earliest_start_time"),
        time_format=config.get("time_format"),
        timezone=config.get("timezone"),
    )


def _make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _drop_constant_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    nunique = df.nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        df = df.drop(columns=constant_cols)
    return df, constant_cols


def _infer_problem_type(y: pd.Series, forced: Optional[str]) -> str:
    if forced:
        forced = forced.lower().strip()
        if forced not in {"classification", "regression"}:
            raise ValueError(f"Invalid problem type: {forced}")
        return forced

    if pd.api.types.is_numeric_dtype(y):
        unique_values = y.nunique(dropna=True)
        if unique_values <= 20:
            return "classification"
        return "regression"
    return "classification"


def _numeric_series_to_minutes(values: pd.Series) -> pd.Series:
    numeric_values = pd.to_numeric(values, errors="coerce")
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    remaining = numeric_values.notna()

    fractional = remaining & ((numeric_values % 1) != 0)
    result.loc[fractional] = numeric_values[fractional] * 60
    remaining &= ~fractional

    hours = remaining & (numeric_values >= 0) & (numeric_values <= 24)
    result.loc[hours] = numeric_values[hours] * 60
    remaining &= ~hours

    hhmm = (
        remaining
        & (numeric_values >= 100)
        & (numeric_values <= 2359)
        & ((numeric_values % 100) < 60)
    )
    result.loc[hhmm] = (
        (numeric_values[hhmm] // 100) * 60 + (numeric_values[hhmm] % 100)
    )
    remaining &= ~hhmm

    minutes = remaining & (numeric_values >= 0) & (numeric_values <= 24 * 60)
    result.loc[minutes] = numeric_values[minutes]
    remaining &= ~minutes

    seconds = remaining & (numeric_values >= 0) & (numeric_values <= 24 * 60 * 60)
    result.loc[seconds] = numeric_values[seconds] / 60.0
    return result


def _apply_timezone(parsed: pd.Series, timezone: Optional[str]) -> pd.Series:
    if timezone is None:
        return parsed
    try:
        if parsed.dt.tz is None:
            return parsed.dt.tz_localize(
                timezone, nonexistent="NaT", ambiguous="NaT"
            )
        return parsed.dt.tz_convert(timezone)
    except Exception as exc:
        raise ValueError(f"Invalid timezone '{timezone}': {exc}") from exc


def _coerce_times_to_minutes(
    series: pd.Series,
    time_format: Optional[str] = None,
    timezone: Optional[str] = None,
) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return _numeric_series_to_minutes(series)

    series_str = series.astype("string").str.strip()
    series_str = series_str.replace({"nan": pd.NA, "NaT": pd.NA})
    numeric_like = series_str.str.fullmatch(r"[+-]?\d+(\.\d+)?")
    numeric_like = numeric_like.fillna(False)
    minutes = pd.Series(np.nan, index=series.index, dtype="float64")

    if numeric_like.any():
        numeric_values = pd.to_numeric(series_str[numeric_like], errors="coerce")
        minutes.loc[numeric_like] = _numeric_series_to_minutes(numeric_values)

    non_numeric = ~numeric_like
    if non_numeric.any():
        parsed = pd.to_datetime(
            series_str[non_numeric], errors="coerce", format=time_format
        )
        parsed = _apply_timezone(parsed, timezone)
        minutes.loc[non_numeric] = (
            parsed.dt.hour * 60 + parsed.dt.minute + parsed.dt.second / 60.0
        )

    return minutes


def _parse_time_cutoff(value: str, time_format: Optional[str]) -> float:
    cutoff_series = pd.Series([value])
    minutes = _coerce_times_to_minutes(cutoff_series, time_format=time_format)
    cutoff = minutes.iloc[0]
    if pd.isna(cutoff):
        raise ValueError(f"Unable to parse earliest start time: {value}")
    return float(cutoff)


def _apply_filters(
    df: pd.DataFrame, filters: Optional[FilterConfig]
) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    summary: Dict[str, Any] = {
        "applied": False,
        "rows_before": int(len(df)),
        "rows_after": int(len(df)),
        "rows_dropped": 0,
        "filters": {},
    }
    warnings: List[str] = []
    if not filters:
        return df, summary, warnings

    sport_column = _normalize_optional_str(filters.sport_column)
    start_time_column = _normalize_optional_str(filters.start_time_column)
    sport_values = _normalize_filter_values(filters.sport_values)
    earliest_start_time = _normalize_optional_str(filters.earliest_start_time)
    time_format = _normalize_optional_str(filters.time_format)
    timezone = _normalize_optional_str(filters.timezone)

    if sport_values and not sport_column:
        raise ValueError("Sport values provided without a sport column.")
    if sport_column and not sport_values:
        raise ValueError("Sport column provided without sport values.")
    if earliest_start_time and not start_time_column:
        raise ValueError("Earliest start time provided without start time column.")
    if start_time_column and not earliest_start_time:
        raise ValueError("Start time column provided without earliest start time.")

    if sport_column and sport_column not in df.columns:
        raise ValueError(f"Sport column not found: {sport_column}")
    if start_time_column and start_time_column not in df.columns:
        raise ValueError(f"Start time column not found: {start_time_column}")

    if not sport_values and not earliest_start_time:
        return df, summary, warnings

    mask = pd.Series(True, index=df.index)
    summary["applied"] = True

    if sport_values:
        normalized_values = [val.strip().casefold() for val in sport_values]
        sport_series = df[sport_column].astype("string").str.strip().str.casefold()
        sport_mask = sport_series.isin(normalized_values)
        summary["filters"]["sport"] = {
            "column": sport_column,
            "values": sport_values,
            "rows_kept": int(sport_mask.sum()),
            "rows_dropped": int((~sport_mask).sum()),
        }
        mask &= sport_mask

    if earliest_start_time:
        cutoff_minutes = _parse_time_cutoff(earliest_start_time, time_format)
        time_minutes = _coerce_times_to_minutes(
            df[start_time_column], time_format=time_format, timezone=timezone
        )
        parsed_count = int(time_minutes.notna().sum())
        if parsed_count == 0:
            raise ValueError(
                f"Unable to parse any start times in column: {start_time_column}"
            )
        time_mask = time_minutes >= cutoff_minutes
        unparsed_count = int(time_minutes.isna().sum())
        if unparsed_count:
            warnings.append(
                f"{unparsed_count} rows have unparseable start times in "
                f"'{start_time_column}'."
            )
        summary["filters"]["start_time"] = {
            "column": start_time_column,
            "earliest_start_time": earliest_start_time,
            "time_format": time_format,
            "timezone": timezone,
            "cutoff_minutes": float(cutoff_minutes),
            "rows_kept": int(time_mask.sum()),
            "rows_dropped": int((~time_mask).sum()),
            "unparsed_rows": unparsed_count,
        }
        mask &= time_mask

    filtered = df.loc[mask].copy()
    summary["rows_after"] = int(len(filtered))
    summary["rows_dropped"] = int(summary["rows_before"] - summary["rows_after"])

    if summary["rows_after"] == 0:
        raise ValueError("No rows remain after applying filters.")

    return filtered, summary, warnings


def _build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_onehot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No usable feature columns found after preprocessing.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def _build_models(problem_type: str, random_state: int) -> Dict[str, Any]:
    if problem_type == "classification":
        return {
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=None,
                max_iter=400,
                random_state=random_state,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
        }
    if problem_type == "regression":
        return {
            "hist_gradient_boosting": HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=None,
                max_iter=400,
                random_state=random_state,
            ),
            "random_forest": RandomForestRegressor(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
        }
    raise ValueError(f"Unknown problem type: {problem_type}")


def _build_cv(
    problem_type: str,
    y: pd.Series,
    random_state: int,
    max_splits: int,
) -> Tuple[Any, int]:
    if problem_type == "classification":
        class_counts = y.value_counts()
        min_count = int(class_counts.min())
        if min_count < 2:
            raise ValueError(
                "Each class needs at least 2 samples for cross-validation."
            )
        n_splits = min(max_splits, min_count)
        return (
            StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            ),
            n_splits,
        )

    n_splits = min(max_splits, len(y))
    if n_splits < 2:
        raise ValueError("Need at least 2 samples for cross-validation.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state), n_splits


def _cv_scoring(problem_type: str, y: pd.Series) -> Tuple[Dict[str, str], str, bool]:
    if problem_type == "classification":
        scoring = {
            "balanced_accuracy": "balanced_accuracy",
            "f1_weighted": "f1_weighted",
        }
        if y.nunique(dropna=True) == 2:
            scoring["roc_auc"] = "roc_auc"
        return scoring, "balanced_accuracy", True

    scoring = {
        "neg_root_mean_squared_error": "neg_root_mean_squared_error",
        "neg_mean_absolute_error": "neg_mean_absolute_error",
        "r2": "r2",
    }
    return scoring, "root_mean_squared_error", False


def _summarize_cv_scores(scores: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key, values in scores.items():
        if not key.startswith("test_"):
            continue
        metric = key.replace("test_", "")
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if metric.startswith("neg_"):
            metric = metric.replace("neg_", "", 1)
            mean = -mean
        summary[metric] = {"mean": mean, "std": std}
    return summary


def _select_best_model(
    cv_results: Dict[str, Dict[str, Dict[str, float]]],
    primary_metric: str,
    greater_is_better: bool,
) -> str:
    best_name: Optional[str] = None
    best_score: Optional[float] = None
    for model_name, metrics in cv_results.items():
        if primary_metric not in metrics:
            continue
        score = metrics[primary_metric]["mean"]
        if best_score is None:
            best_name = model_name
            best_score = score
            continue
        if greater_is_better and score > best_score:
            best_name = model_name
            best_score = score
        if not greater_is_better and score < best_score:
            best_name = model_name
            best_score = score
    if best_name is None:
        raise ValueError("No model produced a valid cross-validation score.")
    return best_name


def _evaluate_holdout(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
) -> Dict[str, Any]:
    predictions = pipeline.predict(X_test)
    metrics: Dict[str, Any] = {}

    if problem_type == "classification":
        metrics["accuracy"] = float(accuracy_score(y_test, predictions))
        metrics["balanced_accuracy"] = float(
            balanced_accuracy_score(y_test, predictions)
        )
        metrics["f1_weighted"] = float(
            f1_score(y_test, predictions, average="weighted")
        )
        metrics["confusion_matrix"] = confusion_matrix(
            y_test, predictions
        ).tolist()
        if y_test.nunique(dropna=True) == 2:
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
        return metrics

    rmse = mean_squared_error(y_test, predictions, squared=False)
    metrics["root_mean_squared_error"] = float(rmse)
    metrics["mean_absolute_error"] = float(mean_absolute_error(y_test, predictions))
    metrics["r2"] = float(r2_score(y_test, predictions))
    return metrics


def _align_features(
    df: pd.DataFrame, expected_columns: List[str]
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = df.copy()
    missing = [col for col in expected_columns if col not in df.columns]
    extra = [col for col in df.columns if col not in expected_columns]
    if missing:
        for col in missing:
            df[col] = np.nan
    if extra:
        df = df.drop(columns=extra)
    df = df[expected_columns]
    return df, missing, extra


def train_pipeline(
    df: pd.DataFrame, config: TrainingConfig
) -> Tuple[Pipeline, Dict[str, Any]]:
    data_warnings: List[str] = []

    df = df.copy()
    df, filter_summary, filter_warnings = _apply_filters(df, config.filters)
    data_warnings.extend(filter_warnings)
    original_rows = len(df)
    df = df.drop_duplicates()
    dropped = original_rows - len(df)
    if dropped:
        data_warnings.append(f"Dropped {dropped} duplicate rows.")

    target_col = config.target_col.strip()
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")

    drop_cols = _normalize_columns(config.drop_cols)
    drop_cols = [col for col in drop_cols if col != target_col]

    target_missing = df[target_col].isna()
    if target_missing.any():
        missing_count = int(target_missing.sum())
        df = df.loc[~target_missing].copy()
        data_warnings.append(
            f"Dropped {missing_count} rows with missing target values."
        )

    y = df[target_col]
    X = df.drop(columns=[target_col] + drop_cols, errors="ignore")
    if X.empty:
        raise ValueError("No feature columns remain after dropping columns.")

    X, constant_cols = _drop_constant_columns(X)
    if constant_cols:
        data_warnings.append(
            f"Dropped constant columns: {', '.join(constant_cols)}"
        )
    if X.empty:
        raise ValueError("No feature columns remain after removing constants.")

    problem_type = _infer_problem_type(y, config.problem_type)
    class_distribution: Optional[Dict[str, int]] = None
    if problem_type == "classification":
        class_counts = y.value_counts()
        if class_counts.min() < 2:
            raise ValueError(
                "Each class needs at least 2 samples for training."
            )
        class_distribution = {
            str(label): int(count) for label, count in class_counts.items()
        }

    use_holdout = len(df) >= config.min_rows_for_holdout
    X_train = X
    y_train = y
    X_test = None
    y_test = None
    if use_holdout:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=config.test_size,
                random_state=config.random_state,
                stratify=y if problem_type == "classification" else None,
            )
        except ValueError as exc:
            data_warnings.append(
                f"Holdout split disabled: {exc}"
            )
            use_holdout = False

    preprocessor, numeric_cols, categorical_cols = _build_preprocessor(X_train)
    models = _build_models(problem_type, config.random_state)
    scoring, primary_metric, greater_is_better = _cv_scoring(
        problem_type, y_train
    )
    cv, n_splits = _build_cv(
        problem_type, y_train, config.random_state, config.max_cv_splits
    )

    cv_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_results[model_name] = _summarize_cv_scores(scores)
        LOGGER.info("CV results for %s: %s", model_name, cv_results[model_name])

    selected_model_name = _select_best_model(
        cv_results, primary_metric, greater_is_better
    )
    selected_model = models[selected_model_name]
    pipeline = Pipeline(
        steps=[("preprocess", preprocessor), ("model", selected_model)]
    )
    pipeline.fit(X_train, y_train)

    holdout_metrics = None
    if use_holdout and X_test is not None and y_test is not None:
        holdout_metrics = _evaluate_holdout(
            pipeline, X_test, y_test, problem_type
        )

    pipeline.fit(X, y)

    metadata: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "problem_type": problem_type,
        "target_col": target_col,
        "drop_cols": drop_cols,
        "filter_config": _filter_config_to_dict(config.filters),
        "filter_summary": filter_summary,
        "feature_columns": X.columns.tolist(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "training_rows": int(len(df)),
        "training_features": int(X.shape[1]),
        "class_distribution": class_distribution,
        "cv_splits": int(n_splits),
        "cv_results": cv_results,
        "primary_metric": primary_metric,
        "selected_model": selected_model_name,
        "holdout_metrics": holdout_metrics,
        "data_warnings": data_warnings,
        "random_state": int(config.random_state),
        "test_size": float(config.test_size),
        "min_rows_for_holdout": int(config.min_rows_for_holdout),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "refit_on_full_data": True,
    }
    return pipeline, metadata


def save_artifacts(output_dir: str, pipeline: Pipeline, metadata: Dict[str, Any]) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "model.joblib"
    metadata_path = output_path / "metadata.json"

    dump({"pipeline": pipeline, "metadata": metadata}, model_path)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)


def load_artifacts(model_dir: str) -> Tuple[Pipeline, Dict[str, Any]]:
    model_path = Path(model_dir) / "model.joblib"
    metadata_path = Path(model_dir) / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    bundle = load(model_path)
    if isinstance(bundle, dict) and "pipeline" in bundle:
        pipeline = bundle["pipeline"]
        metadata = bundle.get("metadata", {})
    else:
        pipeline = bundle
        metadata = {}

    if not metadata and metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    return pipeline, metadata


def train_and_save(
    train_csv: str, config: TrainingConfig, output_dir: str
) -> Dict[str, Any]:
    df = load_csv(train_csv)
    pipeline, metadata = train_pipeline(df, config)
    save_artifacts(output_dir, pipeline, metadata)
    return metadata


def predict_from_csv(
    model_dir: str,
    input_csv: str,
    output_csv: str,
    id_column: Optional[str] = None,
    include_probabilities: bool = False,
    filters: Optional[FilterConfig] = None,
    use_training_filters: bool = True,
) -> Dict[str, Any]:
    pipeline, metadata = load_artifacts(model_dir)
    df = load_csv(input_csv)

    if filters is None and use_training_filters:
        filters = _filter_config_from_metadata(metadata)

    df, filter_summary, filter_warnings = _apply_filters(df, filters)
    for warning in filter_warnings:
        LOGGER.warning(warning)

    expected_columns = metadata.get("feature_columns")
    target_col = metadata.get("target_col")
    drop_cols = _normalize_columns(metadata.get("drop_cols", []))

    output_df = pd.DataFrame()
    id_values = None
    if id_column:
        if id_column not in df.columns:
            raise ValueError(f"ID column not found: {id_column}")
        id_values = df[id_column].copy()

    if target_col and target_col in df.columns:
        df = df.drop(columns=[target_col])

    if drop_cols:
        df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    if expected_columns:
        df, missing, extra = _align_features(df, expected_columns)
        if missing:
            LOGGER.warning("Missing columns filled with NaN: %s", missing)
        if extra:
            LOGGER.warning("Dropped unexpected columns: %s", extra)

    predictions = pipeline.predict(df)
    if id_values is not None:
        output_df[id_column] = id_values.values
    output_df["prediction"] = predictions

    problem_type = metadata.get("problem_type")
    if include_probabilities and problem_type == "classification":
        probabilities = pipeline.predict_proba(df)
        class_labels = pipeline.named_steps["model"].classes_
        for idx, label in enumerate(class_labels):
            output_df[f"proba_{label}"] = probabilities[:, idx]

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_csv, index=False)

    return {
        "rows": int(len(df)),
        "rows_before_filter": filter_summary.get("rows_before"),
        "rows_after_filter": filter_summary.get("rows_after"),
        "filters_applied": bool(filter_summary.get("applied")),
        "filter_summary": filter_summary,
        "filter_warnings": filter_warnings,
        "output_csv": str(output_csv),
        "included_probabilities": bool(include_probabilities),
    }
