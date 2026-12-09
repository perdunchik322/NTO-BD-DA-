import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fill_missing import fill_missing_values


target_column = "campaign_success"
categorical_columns = ["category", "country", "currency", "font_header"]
model_configs = [(15, 100), (31, 100)]
base_dir = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение модели и создание файла предсказаний")
    parser.add_argument("--train", type=Path, default=base_dir / "train.csv")
    parser.add_argument("--test", type=Path, default=base_dir / "test.csv")
    parser.add_argument("--output", type=Path, default=base_dir / "submission.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=base_dir / "artifacts")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    return parser.parse_args()


def load_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    target = train.pop(target_column)

    data = pd.concat([train, test[train.columns]], ignore_index=True)
    numeric_columns = [c for c in data if c not in categorical_columns]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column])
    data, fill_stats = fill_missing_values(data)
    for column in categorical_columns:
        data[column] = data[column].fillna("__missing__").astype("category")
    train_size = len(train)
    return (
        data.iloc[:train_size].copy(),
        data.iloc[train_size:].copy(),
        target.to_numpy(dtype=np.int64),
        fill_stats,
    )


def f1_by_threshold(target, probabilities, thresholds):
    order = np.argsort(probabilities, kind="stable")
    sorted_target = target[order]
    positive_prefix = np.r_[0, np.cumsum(sorted_target)]
    cuts = np.searchsorted(probabilities[order], thresholds, side="left")
    false_negative = positive_prefix[cuts]
    true_negative = cuts - false_negative
    true_positive = positive_prefix[-1] - false_negative
    false_positive = len(target) - cuts - true_positive
    f1_positive = 2 * true_positive / np.maximum(
        2 * true_positive + false_positive + false_negative, 1
    )
    f1_negative = 2 * true_negative / np.maximum(
        2 * true_negative + false_positive + false_negative, 1
    )
    return (f1_positive + f1_negative) / 2


def choose_threshold(target, probabilities):
    thresholds = np.linspace(0.20, 0.65, 451)
    scores = f1_by_threshold(target, probabilities, thresholds)
    # Сглаживание уменьшает влияние случайных пиков метрики.
    smoothed = np.convolve(scores, np.ones(11) / 11, mode="valid")
    return float(thresholds[int(np.argmax(smoothed)) + 5])


def train_models(features, test_features, target, folds, seed, threads):
    split = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(features, target))
    validation_probs = np.zeros(len(target), dtype=float)
    test_probs = np.zeros(len(test_features), dtype=float)
    fold_ids = np.empty(len(target), dtype=int)
    model_scores = []
    for leaves, child_samples in model_configs:
        model_validation_probs = np.zeros(len(target), dtype=float)
        iterations = []
        for fold, (fit_index, validation_index) in enumerate(split):
            model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=3200,
                learning_rate=0.035,
                num_leaves=leaves,
                min_child_samples=child_samples,
                reg_lambda=2.0,
                random_state=42 + fold,
                n_jobs=threads,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(
                features.iloc[fit_index],
                target[fit_index],
                eval_X=features.iloc[validation_index],
                eval_y=target[validation_index],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(150, verbose=False)],
            )
            model_validation_probs[validation_index] = model.predict_proba(features.iloc[validation_index])[:, 1]
            test_probs += model.predict_proba(test_features)[:, 1] / (folds * len(model_configs))
            fold_ids[validation_index] = fold
            iterations.append(int(model.best_iteration_))
        validation_probs += model_validation_probs / len(model_configs)
        model_scores.append({
            "num_leaves": leaves,
            "min_child_samples": child_samples,
            "iterations_by_fold": iterations,
            "validation_roc_auc": float(roc_auc_score(target, model_validation_probs)),
            "validation_log_loss": float(log_loss(target, model_validation_probs)),
        })
    return validation_probs, test_probs, fold_ids, model_scores


def main():
    args = parse_args()
    features, test_features, target, fill_stats = load_data(args.train, args.test)
    validation_probs, test_probs, fold_ids, model_scores = train_models(
        features, test_features, target, args.folds, args.seed, args.threads
    )
    threshold = choose_threshold(target, validation_probs)
    predictions = (test_probs >= threshold).astype(np.int64)
    submission = pd.DataFrame({target_column: predictions})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({target_column: target, "fold": fold_ids, "probability": validation_probs}).to_csv(
        args.artifacts_dir / "validation_predictions.csv", index=False
    )
    pd.DataFrame({"probability": test_probs}).to_csv(
        args.artifacts_dir / "test_probabilities.csv", index=False
    )
    fold_scores = []
    fold_predictions = np.empty(len(target), dtype=int)
    for fold in range(args.folds):
        validation = fold_ids == fold
        fold_threshold = choose_threshold(target[~validation], validation_probs[~validation])
        fold_predictions[validation] = validation_probs[validation] >= fold_threshold
        fold_scores.append({
            "fold": fold + 1,
            "threshold_from_other_folds": fold_threshold,
            "macro_f1": float(f1_score(target[validation], fold_predictions[validation], average="macro")),
        })
    report = {
        "train_rows": len(features),
        "test_rows": len(test_features),
        "feature_count": len(features.columns),
        "positive_rate_train": float(target.mean()),
        "positive_predictions": int(predictions.sum()),
        "validation": "Стратифицированная проверка; ранняя остановка по log loss, порог по прогнозам отложенных частей.",
        "folds": args.folds,
        "seed": args.seed,
        "threshold": threshold,
        "validation_macro_f1": float(f1_score(target, validation_probs >= threshold, average="macro")),
        "validation_macro_f1_at_0_5": float(f1_score(target, validation_probs >= 0.5, average="macro")),
        "validation_roc_auc": float(roc_auc_score(target, validation_probs)),
        "validation_log_loss": float(log_loss(target, validation_probs)),
        "fold_threshold_macro_f1": float(f1_score(target, fold_predictions, average="macro")),
        "per_fold": fold_scores,
        "models": model_scores,
        "filled_values": {k: v for k, v in fill_stats.items() if k != "row_fill_counts"},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__},
    }
    (args.artifacts_dir / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
