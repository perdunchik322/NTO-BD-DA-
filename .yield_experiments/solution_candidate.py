"""Fit the crop-yield model and create the competition CSV.

The three original TabICL members are adapted from
2stage/1task/solution/solution.py, the existing project solution.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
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


SKEWED_COLUMNS = [
    "precip_season_mm", "precip_critical_mm", "field_area_ha",
    "fertilizer_n_kg_ha", "fertilizer_p_kg_ha", "fertilizer_k_kg_ha",
    "organic_kg_ha", "irrigation_mm", "machinery_power_hp",
    "labor_hours_ha", "wind_speed_avg",
]


def numeric_tail_statistics(numeric, n):
    """Measure departures from the median using only training-fold thresholds."""
    fit_numeric = numeric.iloc[:n]
    median = fit_numeric.median()
    spread = robust_scale(fit_numeric)
    continuous = fit_numeric.nunique().to_numpy() > 8
    deviations = ((numeric - median) / spread).fillna(0).to_numpy(np.float32)
    excess = np.log1p((abs(deviations[:, continuous]) - 2.5).clip(0))
    total = excess.sum(axis=1)
    squared = (excess * excess).sum(axis=1)
    missing = numeric.isna().sum(axis=1).to_numpy()
    return total, squared, excess.max(axis=1), missing


def scaled_predictions(frame, n, log_y, checkpoint, total, squared, peak, missing):
    """Standardize the target more strongly for rows with many extreme features."""
    scale = np.sqrt(1 + .22 * total + .14 * squared + .70 * missing)
    frame = frame.assign(tail_total=total, tail_square=squared, tail_peak=peak, missing=missing)
    model = tabicl_model(checkpoint, ["none", "power"], 7., 735, 4)
    model.fit(frame.iloc[:n], (log_y - CENTER) / scale[:n])
    prediction = model.predict(frame.iloc[n:], output_type="mean")
    return CENTER + prediction * scale[n:]


def rare_predictions(frame, n, log_y, checkpoint, total, squared, peak, missing):
    """Fit a separate context with more examples of unusual feature combinations."""
    numeric = frame[NUMERIC_COLUMNS].copy()
    skewed = numeric[SKEWED_COLUMNS]
    skewed_median = skewed.iloc[:n].median()
    logged = np.log((skewed + .04 * skewed_median).clip(lower=.1)).fillna(np.log(skewed_median))
    numeric[SKEWED_COLUMNS] = (logged - logged.iloc[:n].median()) / robust_scale(logged.iloc[:n])
    numeric = numeric.assign(
        season=numeric.harvest_doy - numeric.sowing_doy,
        min_gap=numeric.temp_mean_c - numeric.temp_min_mean_c,
        max_gap=numeric.temp_max_mean_c - numeric.temp_mean_c,
        heat_gdd=numeric.gdd_10 / 70 - numeric.heat_days_ge30,
        soil_gradient=numeric.soil_moisture_avg_pct - numeric.soil_moisture_min_pct,
    )
    fit_numeric = numeric.iloc[:n]
    centered = numeric - fit_numeric.median()
    standardized = (centered / robust_scale(fit_numeric)).fillna(0).to_numpy(np.float32)
    bounded = standardized.clip(-8, 8)
    distance = np.sqrt(LedoitWolf().fit(bounded[:n]).mahalanobis(bounded) / bounded.shape[1])
    severity = total + .5 * distance + .7 * missing
    context = np.flatnonzero(severity[:n] >= np.quantile(severity[:n], .38))
    scale = np.sqrt(1 + .40 * total + .22 * squared + .70 * missing)
    features = frame.assign(
        tail_total=total, tail_square=squared, tail_peak=peak, missing=missing,
        mahalanobis=distance, heat_gdd=standardized[:, numeric.columns.get_loc("heat_gdd")],
        season=standardized[:, numeric.columns.get_loc("season")],
    )
    model = tabicl_model(checkpoint, ["none", "power"], 9., 371, 4)
    model.fit(features.iloc[context], (log_y[context] - CENTER) / scale[context])
    return CENTER + model.predict(features.iloc[n:]) * scale[n:]


def predict_log_yield(train, test, log_y, checkpoint):
    train = train[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    test = test[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    original = original_predictions(train, test, log_y, checkpoint)
    frame = pd.concat([train, test], ignore_index=True)
    n = len(train)
    total, squared, peak, missing = numeric_tail_statistics(frame[NUMERIC_COLUMNS], n)
    scaled = scaled_predictions(frame, n, log_y, checkpoint, total, squared, peak, missing)
    rare = rare_predictions(frame, n, log_y, checkpoint, total, squared, peak, missing)
    scaled_weight = np.minimum(.35, .154 * total[n:])
    rare_weight = np.clip(.10 * (total[n:] - 1.5), 0, .40)
    return (original + scaled_weight * (scaled - original)
            + rare_weight * (rare - original)).clip(min=0)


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
