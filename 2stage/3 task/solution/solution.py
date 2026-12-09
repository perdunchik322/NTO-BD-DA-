import argparse
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits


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
CATBOOST_PARAMS = dict(
    iterations=2300, depth=6, learning_rate=.05, loss_function="RMSE",
    cat_features=CAT_COLUMNS, random_seed=42, thread_count=3,
    verbose=False, allow_writing_files=False,
)


def engineer_features(raw):
    features = raw[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan).copy()
    features[CAT_COLUMNS] = features[CAT_COLUMNS].fillna("missing").astype(object)

    fertilizer_total = (
        features["fertilizer_n_kg_ha"]
        + features["fertilizer_p_kg_ha"]
        + features["fertilizer_k_kg_ha"]
    ).replace(0, np.nan)

    for nutrient in ("n", "p", "k"):
        features[f"fertilizer_{nutrient}_share"] = (
            features[f"fertilizer_{nutrient}_kg_ha"] / fertilizer_total
        )

    all_fertilizer = (
        features["fertilizer_n_kg_ha"]
        + features["fertilizer_p_kg_ha"]
        + features["fertilizer_k_kg_ha"]
        + features["organic_kg_ha"]
    )
    features["fertilizer_total_to_field_area"] = (
        all_fertilizer / features["field_area_ha"].replace(0, np.nan)
    )

    water_supply = features["precip_season_mm"] + features["irrigation_mm"]
    features["irrigation_share"] = (
        features["irrigation_mm"] / water_supply.where(water_supply > 0)
    )
    critical_precipitation = features["precip_critical_mm"]
    seasonal_precipitation = features["precip_season_mm"]
    features["critical_precipitation_share"] = (
        critical_precipitation.where(critical_precipitation >= 0)
        / seasonal_precipitation.where(seasonal_precipitation > 0)
    )
    features["heat_dryness_interaction"] = (
        features["heat_days_ge30"] * features["dry_days_critical"]
    )

    average_moisture = features["soil_moisture_avg_pct"]
    features["soil_moisture_relative_drop"] = (
        (average_moisture - features["soil_moisture_min_pct"])
        / average_moisture.where(average_moisture > 0)
    )

    growing_days = features["harvest_doy"] - features["sowing_doy"]
    heat_sum = features["gdd_10"]
    features["gdd_per_growing_day"] = (
        heat_sum.where(heat_sum >= 0) / growing_days.where(growing_days > 0)
    )

    features["fertilizer_mass_kg"] = all_fertilizer * features["field_area_ha"]
    features["organic_fertilizer_share"] = (
        features["organic_kg_ha"] / all_fertilizer.where(all_fertilizer > 0)
    )

    features["season_days"] = growing_days
    features["water_supply_mm"] = water_supply
    features["water_per_day"] = water_supply / growing_days.where(growing_days > 0)
    dry_days = features["dry_days_critical"]
    features["critical_precipitation_per_dry_day"] = critical_precipitation / (1 + dry_days)
    features["dry_days_per_critical_precipitation"] = (
        dry_days / (1 + critical_precipitation.clip(lower=0))
    )
    features["moisture_dry_days"] = features["soil_moisture_min_pct"] * dry_days
    features["soil_moisture_range"] = average_moisture - features["soil_moisture_min_pct"]
    features["temperature_range"] = features["temp_max_mean_c"] - features["temp_min_mean_c"]
    features["night_temperature_gap"] = features["temp_mean_c"] - features["temp_min_mean_c"]
    features["heat_days_relative"] = (
        features["heat_days_ge30"] / growing_days.where(growing_days > 0)
    )
    features["heat_days_gdd_difference"] = features["heat_days_ge30"] - heat_sum / 70

    nitrogen = features["fertilizer_n_kg_ha"]
    features["fertilizer_n_to_water"] = nitrogen / (1 + water_supply)
    features["fertilizer_n_to_irrigation"] = nitrogen / (1 + features["irrigation_mm"])
    mineral_fertilizer = features[
        ["fertilizer_n_kg_ha", "fertilizer_p_kg_ha", "fertilizer_k_kg_ha"]
    ].sum(axis=1, skipna=False)
    features["mineral_fertilizer_total"] = mineral_fertilizer
    features["mineral_to_organic_fertilizer"] = mineral_fertilizer / (1 + features["organic_kg_ha"])

    machinery_power = features["machinery_power_hp"]
    area = features["field_area_ha"]
    labor_hours = features["labor_hours_ha"]
    features["machine_power_per_area"] = machinery_power / area.where(area > 0)
    features["machine_power_to_labor_hours"] = machinery_power / labor_hours.where(labor_hours > 0)
    features["ph_deviation_from_6_5"] = (features["soil_ph"] - 6.5).abs()
    features["humus_to_salinity"] = features["humus_pct"] / (1 + features["salinity_ec"].clip(lower=0))
    features["humus_fertility_interaction"] = features["humus_pct"] * features["soil_fertility_class"]
    features["slope_precipitation_interaction"] = features["slope_deg"] * seasonal_precipitation
    features["elevation_temperature_interaction"] = features["elevation_m"] * features["temp_mean_c"]
    return features


def robust_scale(counts):
    return ((counts.quantile(.75) - counts.quantile(.25)) / 1.349).replace(0, 1)


def ridge_frames(train, test, clip):
    continuous = [name for name in NUMERIC_COLUMNS if train[name].nunique() > 8]
    lower, q1, median, q3, upper = (
        train[continuous].quantile(p) for p in (clip, .25, .50, .75, 1 - clip)
    )
    spread = (q3 - q1).replace(0, np.nan)

    def transform(frame):
        raw = frame[RAW_COLUMNS].copy()
        values = raw[continuous]
        below = values.lt(lower)
        above = values.gt(upper)
        deviations = (values - median) / spread
        raw[continuous] = values.clip(lower=lower, upper=upper, axis=1)
        raw["tail_count"] = (below | above).sum(axis=1)
        raw["tail_high"] = above.sum(axis=1)
        raw["tail_low"] = below.sum(axis=1)
        raw["tail_abs_max"] = np.log1p(deviations.abs().max(axis=1))
        raw["tail_dev_max"] = np.log1p(deviations.clip(lower=0).max(axis=1))
        raw["tail_dev_min"] = np.log1p(-deviations.clip(upper=0).min(axis=1))
        return raw

    return transform(train), transform(test)


def ridge_basis(train, test, clip=.01):
    train, test = ridge_frames(train, test, clip)
    numeric = [name for name in train if name not in CAT_COLUMNS]
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLUMNS),
    ])
    return transformer.fit_transform(train), transformer.transform(test), len(numeric)


def weighted_ridge(train, test, log_y):
    a, b, size = ridge_basis(train, test, clip=.004)
    row, col = np.triu_indices(size)

    def expand(matrix):
        numeric, categorical = matrix[:, :size], matrix[:, size:]
        products = (numeric[:, :, None] * categorical[:, None, :]).reshape(len(matrix), -1)
        return np.column_stack([
            1.6 * numeric, numeric[:, row] * numeric[:, col], categorical, .52 * products,
        ])

    tail = a[:, size - 6].clip(min=0)
    model = Ridge(alpha=850).fit(expand(a), log_y, sample_weight=1 / (1 + .35 * tail))
    return model.predict(expand(b))


CONTRAST_PAIRS = [
    ("temp_mean_c", "temp_min_mean_c"), ("temp_max_mean_c", "temp_mean_c"),
    ("heat_days_ge30", "gdd_10"), ("heat_days_ge30", "temp_mean_c"),
    ("gdd_10", "temp_mean_c"), ("gdd_10", "harvest_doy"),
    ("soil_ph", "soil_fertility_class"), ("humus_pct", "soil_fertility_class"),
    ("precip_critical_mm", "precip_season_mm"), ("precip_critical_mm", "soil_moisture_avg_pct"),
    ("dry_days_critical", "precip_critical_mm"), ("dry_days_critical", "soil_moisture_avg_pct"),
    ("soil_moisture_min_pct", "soil_moisture_avg_pct"), ("sowing_doy", "harvest_doy"),
    ("machinery_power_hp", "labor_hours_ha"), ("labor_hours_ha", "wind_speed_avg"),
    ("elevation_m", "slope_deg"),
]
PRODUCT_COLUMNS = [
    "precip_critical_mm", "heat_days_ge30", "sowing_doy", "soil_moisture_avg_pct",
    "fertilizer_n_kg_ha", "machinery_power_hp", "soil_ph", "soil_fertility_class",
    "field_area_ha", "gdd_10", "labor_hours_ha", "salinity_ec", "humus_pct", "slope_deg",
]


def pair_features(train, test):
    reference = train[NUMERIC_COLUMNS]
    median, scale = reference.median(), robust_scale(reference)
    correlations = [reference[left].corr(reference[right], method="spearman")
                    for left, right in CONTRAST_PAIRS]

    def transform(frame):
        normalized = (frame[NUMERIC_COLUMNS] - median) / scale
        excess = np.log1p((normalized.abs() - 2.5).clip(lower=0))
        extra = {
            "extremes": excess.sum(axis=1),
            "max_extreme": excess.max(axis=1),
            "extreme_count": (excess > 0).sum(axis=1),
            "missing": normalized.isna().sum(axis=1),
        }
        compressed = np.arcsinh(normalized[PRODUCT_COLUMNS])
        for left, right in combinations(PRODUCT_COLUMNS, 2):
            extra[f"{left}*{right}"] = compressed[left] * compressed[right]
        for (left, right), corr in zip(CONTRAST_PAIRS, correlations):
            extra[f"{left}~{right}"] = normalized[left] - corr * normalized[right]
        return pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)

    return transform(train), transform(test)


def spectral_features(train, test, log_y):
    """Поворот числовых признаков по квадратичной части Ridge."""
    a, b, size = ridge_basis(train, test)
    poly = PolynomialFeatures(2, include_bias=False)
    design = poly.fit_transform(a)
    alpha = 550
    ridge = Ridge(alpha=alpha).fit(design, log_y)
    prior_train = ridge.predict(design)
    prior_test = ridge.predict(poly.transform(b))

    curvature = np.zeros((size, size))
    numeric_pairs = (poly.powers_.sum(axis=1) == 2) & (poly.powers_[:, :size].sum(axis=1) == 2)
    for power, weight in zip(poly.powers_[numeric_pairs, :size], ridge.coef_[numeric_pairs]):
        indices = np.flatnonzero(power)
        if len(indices) == 1:
            curvature[indices[0], indices[0]] = weight
        else:
            left, right = indices
            curvature[left, right] = curvature[right, left] = weight / 2
    values, vectors = np.linalg.eigh(curvature)
    axes = vectors[:, np.argsort(np.abs(values))[-12:]]

    # Диагональ матрицы сглаживания даёт прогноз Ridge без собственной метки строки.
    design -= design.mean(axis=0)
    gram = design @ design.T
    gram.flat[::len(gram) + 1] += alpha
    factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    inverse_diagonal = np.empty(len(gram))
    for start in range(0, len(gram), 256):
        indices = np.arange(start, min(start + 256, len(gram)))
        rhs = np.zeros((len(gram), len(indices)))
        rhs[indices, np.arange(len(indices))] = 1
        inverse_diagonal[indices] = cho_solve(factor, rhs, check_finite=False)[
            indices, np.arange(len(indices))
        ]
    leverage = (1 + 1 / len(gram) - alpha * inverse_diagonal).clip(0, .97)
    leave_one_out = log_y - (log_y - prior_train) / (1 - leverage)

    def transform(frame, matrix, prior):
        numeric = matrix[:, :size]
        extra = pd.DataFrame(numeric @ axes, index=frame.index,
                             columns=[f"quadratic_axis_{j}" for j in range(axes.shape[1])])
        extra["quadratic_score"] = (numeric @ curvature * numeric).sum(axis=1)
        extra["ridge_prior"] = prior
        return pd.concat([frame, extra], axis=1)

    return transform(train, a, leave_one_out), transform(test, b, prior_test)


def kernel_inputs(train, test):
    train_num, test_num = train[NUMERIC_COLUMNS], test[NUMERIC_COLUMNS]
    median = train_num.median()
    lower, upper = train_num.quantile(.01), train_num.quantile(.99)
    scale = robust_scale(train_num)
    continuous = train_num.nunique() > 8
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    train_cat, test_cat = encoder.fit_transform(train[CAT_COLUMNS]), encoder.transform(test[CAT_COLUMNS])
    center = train_cat.mean(axis=0)

    def transform(numeric, categories):
        standardized = ((numeric.fillna(median) - median) / scale).to_numpy(dtype=np.float32)
        positive = np.log1p(np.maximum(standardized[:, continuous] - 2.7, 0))
        negative = np.log1p(np.maximum(-standardized[:, continuous] - 2.7, 0))
        tail = positive + negative
        extras = np.column_stack([
            tail.sum(axis=1), tail.max(axis=1), positive.sum(axis=1), negative.sum(axis=1),
            (tail > 0).sum(axis=1), numeric.isna().sum(axis=1), positive * .4, negative * .4,
        ]).astype(np.float32)
        numeric = numeric.clip(lower, upper, axis=1).fillna(median).to_numpy(dtype=np.float32)
        return numeric, categories - center, extras

    a, cat_a, tail_a = transform(train_num, train_cat)
    b, cat_b, tail_b = transform(test_num, test_cat)
    numeric_scaler = StandardScaler().fit(a)
    tail_scaler = StandardScaler().fit(tail_a)
    return ((numeric_scaler.transform(a), cat_a, tail_scaler.transform(tail_a)),
            (numeric_scaler.transform(b), cat_b, tail_scaler.transform(tail_b)))


def mixed_kernel(left, right):
    a, cat_a, tail_a = left
    b, cat_b, tail_b = right
    norm_a, norm_b = (a ** 2).mean(axis=1), (b ** 2).mean(axis=1)
    dot = (a @ b.T) / a.shape[1]
    categorical = (cat_a @ cat_b.T) / len(CAT_COLUMNS)
    extremes = (tail_a @ tail_b.T) / tail_a.shape[1]
    normalization = (1 + .25 * norm_a[:, None]) * (1 + .25 * norm_b[None, :])
    return (1.6 * dot ** 2 / normalization + .6 * dot + .12 * extremes
            + .3 * (.35 * categorical + .5 * categorical * dot + .25 * categorical ** 2)
            + .25 * dot ** 3 / normalization ** 1.5
            + 1.2 * np.exp(-.45 * (norm_a[:, None] + norm_b[None, :] - 2 * dot)))


def kernel_ridge(train, test, log_y):
    a, b = kernel_inputs(train, test)
    kernel = mixed_kernel(a, a)
    kernel.flat[::len(kernel) + 1] += .50
    shift = log_y.mean()
    factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
    weights = cho_solve(factor, (log_y - shift).astype(np.float32), check_finite=False)
    return mixed_kernel(b, a) @ weights + shift


def catboost_predict(train, test, target, **overrides):
    model = CatBoostRegressor(**(CATBOOST_PARAMS | overrides))
    model.fit(train, target)
    return model.predict(test)


def previous_predictions(train, test, yield_values):
    log_y = np.log1p(yield_values)
    cat = catboost_predict(train, test, log_y)
    a, b, _ = ridge_basis(train, test)
    expansion = PolynomialFeatures(2, include_bias=False)
    ridge = Ridge(alpha=400).fit(expansion.fit_transform(a), log_y)
    return .55 * cat + .45 * ridge.predict(expansion.transform(b))


def predict_log_yield(train, test, yield_values):
    log_y = np.log1p(yield_values)

    cat = catboost_predict(train, test, log_y)
    pair_train, pair_test = pair_features(train, test)
    pairs = catboost_predict(pair_train, pair_test, log_y, depth=5, learning_rate=.045)
    spectral_train, spectral_test = spectral_features(train, test, log_y)
    spectral = catboost_predict(spectral_train, spectral_test, log_y, iterations=1550,
                                 depth=4, learning_rate=.032)
    root = catboost_predict(train, test, np.sqrt(yield_values), depth=5, learning_rate=.045)
    root_log = np.log1p(root.clip(min=0) ** 2)
    ridge = weighted_ridge(train, test, log_y)
    kernel = kernel_ridge(train, test, log_y)
    combined = .15 * cat + .24 * pairs + .18 * spectral + .10 * root_log + .25 * ridge + .08 * kernel
    return (3.6 + 1.12 * (combined - 3.6)).clip(min=0)


TABICL_ENGINEERED_COLUMNS = [
    "season_days", "heat_days_gdd_difference", "humus_to_salinity", "water_supply_mm",
    "machine_power_per_area", "fertilizer_n_share", "ph_deviation_from_6_5",
    "soil_moisture_range", "critical_precipitation_share", "temperature_range",
    "night_temperature_gap", "dry_days_per_critical_precipitation",
]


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


def tabicl_log_yield(raw_train, raw_test, yield_values, checkpoint):
    from tabicl import TabICLRegressor

    def fit_predict(train, test, target, *, scale_tails=False):
        model = TabICLRegressor(
            model_path=checkpoint,
            allow_auto_download=False,
            n_estimators=3 if scale_tails else 2,
            norm_methods=["none", "power", "quantile"] if scale_tails else ["none", "power"],
            outlier_threshold=7.0 if scale_tails else 5.0,
            random_state=861 if scale_tails else 67,
            n_jobs=4 if scale_tails else 5,
            batch_size=1,
            device="cpu",
            use_amp=False,
        )
        return model.fit(train, target).predict(test)

    train = raw_train[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    test = raw_test[RAW_COLUMNS].replace([np.inf, -np.inf], np.nan)
    log_y = np.log1p(yield_values)
    raw_prediction = fit_predict(train, test, log_y)

    (tail_train, train_scale), (tail_test, test_scale) = tail_inputs(train, test)
    center = 3.6
    scaled_prediction = fit_predict(
        tail_train, tail_test, (log_y - center) / train_scale, scale_tails=True,
    )
    tail_prediction = center + test_scale * scaled_prediction

    columns = RAW_COLUMNS + TABICL_ENGINEERED_COLUMNS
    engineered_train = engineer_features(raw_train)[columns].replace([np.inf, -np.inf], np.nan)
    engineered_test = engineer_features(raw_test)[columns].replace([np.inf, -np.inf], np.nan)
    engineered_prediction = fit_predict(engineered_train, engineered_test, log_y)
    return (.40 * raw_prediction + .35 * tail_prediction + .25 * engineered_prediction).clip(min=0)


def validate(raw_train, yield_values, checkpoint=None):
    train = engineer_features(raw_train)
    errors = np.empty((len(train), 2))
    log_y = np.log1p(yield_values)
    for fold, (fit, val) in enumerate(KFold(5, shuffle=True, random_state=42).split(train), 1):
        a, b = train.iloc[fit], train.iloc[val]
        target = yield_values[fit]
        if checkpoint is None:
            prev = previous_predictions(a, b, target)
            updated = predict_log_yield(a, b, target)
        else:
            prev = predict_log_yield(a, b, target)
            updated = tabicl_log_yield(raw_train.iloc[fit], raw_train.iloc[val], target, checkpoint)
        errors[val] = np.column_stack([prev, updated]) - log_y[val, None]
        before, after = np.sqrt((errors[val] ** 2).mean(axis=0))
        print(f"Фолд {fold} — RMSLE {before:.6f} → {after:.6f}", flush=True)
    for name, rmsle in zip(("Предыдущее решение", "Обновлённое решение"),
                           np.sqrt((errors ** 2).mean(axis=0))):
        print(f"{name} — RMSLE {rmsle:.6f}, S {100 * (1 - np.log1p(rmsle)):.4f}")


def main():
    script_dir = Path(__file__).resolve().parent
    directory = next(
        (path for path in (Path.cwd(), script_dir, script_dir.parent)
         if (path / "train.csv").is_file() and (path / "test.csv").is_file()),
        Path.cwd(),
    )
    parser = argparse.ArgumentParser(description="Прогноз урожайности сельхозкультуры")
    parser.add_argument("--train", type=Path, default=directory / "train.csv")
    parser.add_argument("--test", type=Path, default=directory / "test.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", action="store_true", help="сравнить модели на пяти фолдах")
    parser.add_argument("--tabicl-checkpoint", type=Path,
                        help="путь к локальному файлу весов TabICL для усиленного ансамбля")
    args = parser.parse_args()
    checkpoint = args.tabicl_checkpoint
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"Файл весов TabICL не найден: {checkpoint}")
    output_name = "submission_tabicl.csv" if checkpoint is not None else "submission.csv"
    output = args.output if args.output is not None else args.train.parent / output_name

    raw_train = pd.read_csv(args.train)
    yield_values = raw_train.pop(TARGET).to_numpy()
    raw_test = pd.read_csv(args.test)
    with threadpool_limits(limits=3):
        if args.validate:
            validate(raw_train, yield_values, checkpoint)
        if checkpoint is None:
            log_predictions = predict_log_yield(
                engineer_features(raw_train), engineer_features(raw_test), yield_values,
            )
        else:
            log_predictions = tabicl_log_yield(raw_train, raw_test, yield_values, checkpoint)
        predictions = np.expm1(log_predictions)
    if not np.isfinite(predictions).all():
        raise ValueError("Модель вернула неконечные прогнозы")
    with NamedTemporaryFile(mode="w", dir=output.parent, suffix=".csv", delete=False) as file:
        pd.DataFrame({TARGET: predictions}).to_csv(file, index=False)
    Path(file.name).replace(output)


if __name__ == "__main__":
    main()
