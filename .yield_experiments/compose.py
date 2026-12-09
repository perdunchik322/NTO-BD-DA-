from pathlib import Path
src=Path('2stage/1task/solution/solution.py').read_text()
columns=src[src.index('TARGET = '):src.index('CATBOOST_PARAMS')]
tail=src[src.index('def tail_inputs'):src.index('def tabicl_log_yield')]
frames=src[src.index('TABICL_ENGINEERED_COLUMNS = '):src.index('def tail_inputs')]
text='''"""Fit the crop-yield model and create the competition CSV.

The three original TabICL members are adapted from
2stage/1task/solution/solution.py, the existing project solution.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tabicl import TabICLRegressor
from threadpoolctl import threadpool_limits


SEED = 42
CENTER = 3.6

'''
text+=columns+frames+'''
def robust_scale(frame):
    return ((frame.quantile(.75) - frame.quantile(.25)) / 1.349).replace(0, 1)


def engineered_features(frame):
    features = frame.copy()
    mineral = sum(features[f"fertilizer_{element}_kg_ha"] for element in ("n", "p", "k"))
    water = features["precip_season_mm"] + features["irrigation_mm"]
    dry_days = features["dry_days_critical"]
    return features.assign(
        season_days=features["harvest_doy"] - features["sowing_doy"],
        heat_days_gdd_difference=features["heat_days_ge30"] - features["gdd_10"] / 70,
        humus_to_salinity=features["humus_pct"] / (1 + features["salinity_ec"].clip(lower=0)),
        water_supply_mm=water,
        machine_power_per_area=features["machinery_power_hp"] / features["field_area_ha"].where(
            features["field_area_ha"] > 0),
        fertilizer_n_share=features["fertilizer_n_kg_ha"] / mineral.replace(0, np.nan),
        ph_deviation_from_6_5=(features["soil_ph"] - 6.5).abs(),
        soil_moisture_range=features["soil_moisture_avg_pct"] - features["soil_moisture_min_pct"],
        critical_precipitation_share=features["precip_critical_mm"].where(
            features["precip_critical_mm"] >= 0) / features["precip_season_mm"].where(
                features["precip_season_mm"] > 0),
        temperature_range=features["temp_max_mean_c"] - features["temp_min_mean_c"],
        night_temperature_gap=features["temp_mean_c"] - features["temp_min_mean_c"],
        dry_days_per_critical_precipitation=dry_days / (1 + features["precip_critical_mm"].clip(lower=0)),
    )[RAW_COLUMNS + TABICL_ENGINEERED_COLUMNS]


'''+tail+'''def tabicl_model(checkpoint, methods, threshold, seed, threads):
    return TabICLRegressor(
        model_path=checkpoint,
        allow_auto_download=False,
        n_estimators=len(methods),
        norm_methods=methods,
        outlier_threshold=threshold,
        random_state=seed,
        n_jobs=threads,
        batch_size=1,
        device="cpu",
        use_amp=False,
    )


def original_predictions(train, test, log_y, checkpoint):
    raw_model = tabicl_model(checkpoint, ["none", "power"], 5., 67, 5)
    raw = raw_model.fit(train, log_y).predict(test)
    del raw_model

    (tail_train, train_scale), (tail_test, test_scale) = tail_inputs(train, test)
    tail_model = tabicl_model(checkpoint, ["none", "power", "quantile"], 7., 861, 4)
    adjusted = tail_model.fit(tail_train, (log_y - CENTER) / train_scale).predict(tail_test)
    tail = CENTER + test_scale * adjusted
    del tail_model

    derived_model = tabicl_model(checkpoint, ["none", "power"], 5., 67, 5)
    derived = derived_model.fit(engineered_features(train), log_y).predict(engineered_features(test))
    return (.40 * raw + .35 * tail + .25 * derived).clip(min=0)


def scaled_predictions(train, test, log_y, checkpoint):
    """Standardize the target more strongly for rows with many extreme features."""
    n = len(train)
    frame = pd.concat([train, test], ignore_index=True)
    numeric = frame[NUMERIC_COLUMNS]
    fit_numeric = numeric.iloc[:n]
    median = fit_numeric.median()
    spread = robust_scale(fit_numeric)
    continuous = numeric.nunique().to_numpy() > 8
    deviations = ((numeric - median) / spread).fillna(0).to_numpy(np.float32)
    excess = np.log1p((abs(deviations[:, continuous]) - 2.5).clip(0))
    total = excess.sum(axis=1)
    squared = (excess * excess).sum(axis=1)
    missing = numeric.isna().sum(axis=1).to_numpy()
    scale = np.sqrt(1 + .22 * total + .14 * squared + .70 * missing)
    frame = frame.assign(
        tail_total=total, tail_square=squared, tail_peak=excess.max(axis=1), missing=missing,
    )
    model = tabicl_model(checkpoint, ["none", "power"], 7., 735, 4)
    model.fit(frame.iloc[:n], (log_y - CENTER) / scale[:n])
    prediction = model.predict(frame.iloc[n:], output_type="mean")
    return CENTER + prediction * scale[n:]


def predict_log_yield(train, test, log_y, checkpoint):
    train = train[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    test = test[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    original = original_predictions(train, test, log_y, checkpoint)
    scaled = scaled_predictions(train, test, log_y, checkpoint)
    return (.70 * original + .30 * scaled).clip(min=0)


def rmsle_from_logs(actual, predicted):
    return np.sqrt(np.mean(np.square(actual - predicted)))


def validate(train, log_y, checkpoint):
    oof = np.empty(len(train))
    for fold, (fit, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(train), 1):
        oof[val] = predict_log_yield(train.iloc[fit], train.iloc[val], log_y[fit], checkpoint)
        print(f"Fold {fold}: RMSLE {rmsle_from_logs(log_y[val], oof[val]):.6f}", flush=True)
    rmsle = rmsle_from_logs(log_y, oof)
    print(f"OOF RMSLE {rmsle:.6f}, S {100 * (1 - np.log1p(rmsle)):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Predict crop yield in test.csv row order.")
    data_path = Path("2stage/1task") if Path("2stage/1task/train.csv").is_file() else Path(".")
    parser.add_argument("--train", type=Path, default=data_path / "train.csv")
    parser.add_argument("--test", type=Path, default=data_path / "test.csv")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--tabicl-checkpoint", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if not args.tabicl_checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.tabicl_checkpoint}")
    if args.output.resolve() in (args.train.resolve(), args.test.resolve()):
        parser.error("output must be different from the inputs")

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    log_y = np.log1p(train.pop(TARGET).to_numpy())
    with threadpool_limits(limits=3):
        if args.validate:
            validate(train, log_y, args.tabicl_checkpoint)
        predictions = np.expm1(predict_log_yield(train, test, log_y, args.tabicl_checkpoint))
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite crop yield prediction")

    with NamedTemporaryFile(mode="w", dir=args.output.parent, suffix=".csv", delete=False) as file:
        pd.DataFrame({TARGET: predictions}).to_csv(file, index=False)
    Path(file.name).replace(args.output)
    print(f"Wrote {len(predictions)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
'''
Path('.yield_experiments/solution_candidate.py').write_text(text)
