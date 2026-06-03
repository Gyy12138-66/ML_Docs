# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Keep local batch runs quiet and offline-friendly before TabPFN initializes.
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from tabpfn import TabPFNRegressor


FEATURES = [
    "Tg (K)",
    "Tx (K)",
    "Tl (K)",
    "TEN",
    "δ (%)",
    "VA  (Å3)",
    "Sm(J/mol·K)",
]
TARGET = "Dmax (mm)"


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    x: np.ndarray
    y: np.ndarray


def configure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run 10-fold TabPFN Dmax regression repeatedly with different "
            "random seeds and report R2 stability."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "1-s2.0-S0925838821050167-mmc1.csv",
        help="CSV file containing the Dmax dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(__file__).resolve().parent / "tabpfn-v3-regressor-v3_default.ckpt",
        help="Local TabPFN checkpoint.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit seeds to evaluate, for example: --seeds 0 1 2 42 3027.",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="First seed when --seeds is not provided.",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=10,
        help="Number of consecutive seeds when --seeds is not provided.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=10,
        help="Number of CV folds.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=8,
        help="TabPFN ensemble estimators, matching the notebook default.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="TabPFN device, for example auto, cpu, cuda.",
    )
    parser.add_argument(
        "--show-progress-bar",
        action="store_true",
        help="Show TabPFN progress bars during fit/predict.",
    )
    parser.add_argument(
        "--include-log1p",
        action="store_true",
        help="Also evaluate the log1p target transform used in the notebook.",
    )
    parser.add_argument(
        "--experiment",
        choices=["auto", "baseline", "opt"],
        default="auto",
        help=(
            "Result folder policy when --output-dir is omitted. "
            "auto stores opt* prefixes under output/Opt and other runs under output/Baseline."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for summary and per-fold CSV files. Overrides --experiment.",
    )
    parser.add_argument(
        "--output-prefix",
        default="tabpfn_seed_cv_r2",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save out-of-fold predictions for each seed.",
    )
    return parser.parse_args()


def resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None:
        return list(dict.fromkeys(args.seeds))
    if args.seed_count <= 0:
        raise ValueError("--seed-count must be positive.")
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir.resolve()

    script_dir = Path(__file__).resolve().parent
    experiment = args.experiment
    if experiment == "auto":
        prefix = args.output_prefix.lower()
        experiment = "opt" if prefix.startswith("opt") else "baseline"

    folder = "Opt" if experiment == "opt" else "Baseline"
    return script_dir / "output" / folder


def load_dataset(data_path: Path) -> Dataset:
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(data_path)
    missing = [name for name in [*FEATURES, TARGET] if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    x = df[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    y = pd.to_numeric(df[TARGET], errors="raise").to_numpy(dtype=np.float32)
    return Dataset(frame=df, x=x, y=y)


def make_model(args: argparse.Namespace, seed: int) -> TabPFNRegressor:
    if not args.model_path.exists():
        raise FileNotFoundError(args.model_path)

    return TabPFNRegressor(
        model_path=args.model_path,
        n_estimators=args.n_estimators,
        device=args.device,
        random_state=seed,
        show_progress_bar=args.show_progress_bar,
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residual = y_true - y_pred
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_predict_fold(
    args: argparse.Namespace,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    transform: str,
) -> np.ndarray:
    model = make_model(args, seed)
    if transform == "log1p":
        model.fit(x_train, np.log1p(y_train))
        return np.expm1(model.predict(x_valid))

    model.fit(x_train, y_train)
    return model.predict(x_valid)


def evaluate_seed(
    args: argparse.Namespace,
    dataset: Dataset,
    seed: int,
    transform: str,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]], np.ndarray]:
    cv = KFold(n_splits=args.n_splits, shuffle=True, random_state=seed)
    y = dataset.y
    predictions = np.empty(y.shape, dtype=np.float64)
    fold_rows: list[dict[str, float | int | str]] = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(dataset.x), start=1):
        started = time.perf_counter()
        fold_pred = fit_predict_fold(
            args,
            seed,
            dataset.x[train_idx],
            y[train_idx],
            dataset.x[valid_idx],
            transform,
        )
        elapsed = time.perf_counter() - started
        predictions[valid_idx] = np.asarray(fold_pred, dtype=np.float64)

        metrics = regression_metrics(y[valid_idx], fold_pred)
        row = {
            "seed": seed,
            "target_transform": transform,
            "fold": fold,
            "train_n": int(len(train_idx)),
            "valid_n": int(len(valid_idx)),
            "fold_r2": metrics["r2"],
            "fold_rmse": metrics["rmse"],
            "fold_mae": metrics["mae"],
            "elapsed_sec": elapsed,
        }
        fold_rows.append(row)
        print(
            f"seed={seed:>5} transform={transform:<5} fold={fold:02d}/{args.n_splits} "
            f"r2={metrics['r2']:.4f} rmse={metrics['rmse']:.4f} elapsed={elapsed:.1f}s",
            flush=True,
        )

    fold_r2 = np.array([row["fold_r2"] for row in fold_rows], dtype=np.float64)
    oof = regression_metrics(y, predictions)
    summary = {
        "seed": seed,
        "target_transform": transform,
        "n_samples": int(len(y)),
        "n_splits": int(args.n_splits),
        "n_estimators": int(args.n_estimators),
        "fold_r2_mean": float(np.mean(fold_r2)),
        "fold_r2_std": float(np.std(fold_r2, ddof=1)),
        "fold_r2_min": float(np.min(fold_r2)),
        "fold_r2_max": float(np.max(fold_r2)),
        "oof_r2": oof["r2"],
        "oof_rmse": oof["rmse"],
        "oof_mae": oof["mae"],
    }
    return summary, fold_rows, predictions


def main() -> None:
    configure_utf8_stdout()
    args = parse_args()
    args.data = args.data.resolve()
    args.model_path = args.model_path.resolve()
    args.output_dir = resolve_output_dir(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seeds = resolve_seeds(args)
    transforms = ["raw", "log1p"] if args.include_log1p else ["raw"]
    dataset = load_dataset(args.data)

    print(f"data: {args.data}")
    print(f"model: {args.model_path}")
    print(f"samples: {len(dataset.y)}")
    print(f"features: {', '.join(FEATURES)}")
    print(f"seeds: {seeds}")
    print(f"target transforms: {transforms}")
    print(f"output dir: {args.output_dir}")

    summaries: list[dict[str, float | int | str]] = []
    fold_details: list[dict[str, float | int | str]] = []
    prediction_frames: list[pd.DataFrame] = []

    for transform in transforms:
        for seed in seeds:
            summary, folds, oof_pred = evaluate_seed(args, dataset, seed, transform)
            summaries.append(summary)
            fold_details.extend(folds)

            if args.save_predictions:
                frame = pd.DataFrame(
                    {
                        "row": np.arange(len(dataset.y)),
                        "seed": seed,
                        "target_transform": transform,
                        "actual_dmax": dataset.y,
                        "oof_prediction": oof_pred,
                    }
                )
                if "Alloy composition" in dataset.frame.columns:
                    frame.insert(1, "alloy", dataset.frame["Alloy composition"])
                prediction_frames.append(frame)

            print(
                f"SUMMARY seed={seed:>5} transform={transform:<5} "
                f"fold_r2_mean={summary['fold_r2_mean']:.4f} "
                f"oof_r2={summary['oof_r2']:.4f} "
                f"oof_rmse={summary['oof_rmse']:.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(summaries).sort_values(
        ["target_transform", "oof_r2"],
        ascending=[True, False],
    )
    folds_df = pd.DataFrame(fold_details)

    summary_path = args.output_dir / f"{args.output_prefix}_summary.csv"
    folds_path = args.output_dir / f"{args.output_prefix}_folds.csv"
    summary_df.to_csv(summary_path, index=False)
    folds_df.to_csv(folds_path, index=False)

    print("\nR2 summary ranked by OOF R2:")
    print(summary_df.to_string(index=False))
    print(f"\nsaved summary: {summary_path}")
    print(f"saved fold details: {folds_path}")

    if args.save_predictions and prediction_frames:
        predictions_path = args.output_dir / f"{args.output_prefix}_predictions.csv"
        pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)
        print(f"saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()
