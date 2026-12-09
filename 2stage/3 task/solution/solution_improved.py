"""Fit the crop-yield model and create the competition CSV.

The original TabICL ensemble is adapted from 2stage/1task/solution/solution.py.
The new members use TabAbax by the BaiRong Tabular Model R&D Team.
Inference code: https://github.com/tababax-research/TabAbax
Code revision: 1de24dd94ab40dc7671543c5c1575f7c8b908be0
Weights: https://huggingface.co/tababax-ai/TabAbax/tree/039e4f239d06a4d631e38c15bc23ef195ed8cf79
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tababax import TabAbaxRegressor
from tabicl import TabICLRegressor
from threadpoolctl import threadpool_limits


SEED = 42
CENTER = 3.6

TARGET = "yield_t_ha"
CAT_COLUMNS = [
    "crop_type", "soil_type", "region", "irrigation_method",
    "tillage_type", "previous_crop", "seed_variety",
]
NUMERIC_COLUMNS = [
    'drainage', 'hail_event', 'drought_flag', 'precip_season_mm',
    'precip_critical_mm', 'temp_mean_c', 'temp_max_mean_c', 'temp_min_mean_c',
    'gdd_10', 'heat_days_ge30', 'frost_days_after_sowing', 'dry_days_critical',
    'soil_moisture_avg_pct', 'soil_moisture_min_pct', 'field_area_ha', 'slope_deg',
    'elevation_m', 'soil_ph', 'humus_pct', 'salinity_ec',
    'fertilizer_n_kg_ha', 'fertilizer_p_kg_ha', 'fertilizer_k_kg_ha', 'organic_kg_ha',
    'irrigation_mm', 'seed_quality_class', 'soil_fertility_class', 'sowing_doy',
    'harvest_doy', 'machinery_power_hp', 'labor_hours_ha', 'wind_speed_avg',
    'fuel_price_index',
]
RAW_COLUMNS = CAT_COLUMNS + NUMERIC_COLUMNS
TABICL_ENGINEERED_COLUMNS = [
    "season_days", "heat_days_gdd_difference", "humus_to_salinity", "water_supply_mm",
    "machine_power_per_area", "fertilizer_n_share", "ph_deviation_from_6_5",
    "soil_moisture_range", "critical_precipitation_share", "temperature_range",
    "night_temperature_gap", "dry_days_per_critical_precipitation",
]



def robust_scale(frame):
    return ((frame.quantile(.75) - frame.quantile(.25)) / 1.349).replace(0, 1)


def engineered_features(frame):
    features = frame.copy()
    features[CAT_COLUMNS] = features[CAT_COLUMNS].fillna("missing").astype(object)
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


def tail_inputs(train, test):
    continuous = [name for name in NUMERIC_COLUMNS if train[name].nunique() > 8]
    reference = train[continuous]
    median, scale = reference.median(), robust_scale(reference)

    def transform(frame):
        standardized = (frame[continuous] - median) / scale
        excess = np.log1p((standardized.abs() - 2.5).clip(lower=0))
        total = excess.sum(axis=1)
        enriched = frame.assign(
            extreme_sum=total,
            extreme_max=excess.max(axis=1),
            extreme_count=(excess > 0).sum(axis=1),
            absent_count=frame.isna().sum(axis=1),
        )
        return enriched, np.sqrt(1 + .12 * total.to_numpy())

    return transform(train), transform(test)


def tabicl_model(checkpoint, methods, threshold, seed, threads):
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


def tababax_predictions(train, test, log_y, checkpoint, *, scaled):
    model = TabAbaxRegressor(
        model_path=checkpoint,
        allow_auto_download=False,
        n_estimators=1,
        norm_methods="power" if scaled else "none",
        outlier_threshold=7 if scaled else 5,
        random_state=SEED,
        batch_size=1,
        device="cpu",
        use_amp=False,
        n_jobs=4,
    )
    if scaled:
        (train, train_scale), (test, test_scale) = tail_inputs(train, test)
        model.fit(train, (log_y - CENTER) / train_scale)
        return CENTER + test_scale * model.predict(test)
    return model.fit(train, log_y).predict(test)


def blend_predictions(tabicl, raw, scaled):
    tababax = .65 * raw + .35 * scaled
    return (.25 * tabicl + .75 * tababax).clip(min=0)


def predict_log_yield(train, test, log_y, tabicl_checkpoint, tababax_checkpoint):
    train = train[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    test = test[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    tabicl = original_predictions(train, test, log_y, tabicl_checkpoint)
    raw = tababax_predictions(train, test, log_y, tababax_checkpoint, scaled=False)
    scaled = tababax_predictions(train, test, log_y, tababax_checkpoint, scaled=True)
    return blend_predictions(tabicl, raw, scaled)


def rmsle_from_logs(actual, predicted):
    return np.sqrt(np.mean(np.square(actual - predicted)))


def validate(train, log_y, tabicl_checkpoint, tababax_checkpoint):
    oof = np.empty(len(train))
    for fold, (fit, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(train), 1):
        oof[val] = predict_log_yield(
            train.iloc[fit], train.iloc[val], log_y[fit], tabicl_checkpoint, tababax_checkpoint,
        )
        print(f"Fold {fold}: RMSLE {rmsle_from_logs(log_y[val], oof[val]):.6f}", flush=True)
    rmsle = rmsle_from_logs(log_y, oof)
    print(f"OOF RMSLE {rmsle:.6f}, S {100 * (1 - np.log1p(rmsle)):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Predict crop yield in test.csv row order.")
    data_path = Path(__file__).resolve().parent.parent
    parser.add_argument("--train", type=Path, default=data_path / "train.csv")
    parser.add_argument("--test", type=Path, default=data_path / "test.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tabicl-checkpoint", type=Path, required=True)
    parser.add_argument("--tababax-checkpoint", type=Path, required=True)
    parser.add_argument("--validate", action="store_true", help="run five-fold CV before fitting all rows")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.train.parent / "submission.csv"
    checkpoints = (args.tabicl_checkpoint, args.tababax_checkpoint)
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            parser.error(f"checkpoint not found: {checkpoint}")
    if output.resolve() in {path.resolve() for path in (args.train, args.test, *checkpoints)}:
        parser.error("output must be different from the inputs")

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    log_y = np.log1p(train.pop(TARGET).to_numpy())
    with threadpool_limits(limits=3):
        if args.validate:
            validate(train, log_y, *checkpoints)
        predictions = np.expm1(predict_log_yield(train, test, log_y, *checkpoints))
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite crop yield prediction")

    with NamedTemporaryFile(mode="w", dir=output.parent, suffix=".csv", delete=False) as file:
        pd.DataFrame({TARGET: predictions}).to_csv(file, index=False)
    Path(file.name).replace(output)
    print(f"Wrote {len(predictions)} rows to {output}", flush=True)


if __name__ == "__main__":
    main()
