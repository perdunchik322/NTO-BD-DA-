from collections import Counter, defaultdict
import math


categorical_columns = frozenset(
    {"category", "country", "currency", "font_header"}
)
target_column = "campaign_success"
group_columns = ("goal_usd", "duration_days")


def as_number(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def fill_missing_rows(records, *, min_common=5, rtol=1e-11, atol=1e-11):
    result = [dict(row) for row in records]
    if not result:
        return result, {"n_rows": 0, "n_filled": 0, "n_rows_filled": 0}
    numeric = [
        column
        for column in result[0]
        if column not in categorical_columns and column != target_column
    ]
    observed = []
    groups = defaultdict(list)
    for index, row in enumerate(result):
        values = {}
        for column in numeric:
            number = as_number(row.get(column))
            if number is not None:
                values[column] = number
        observed.append(values)
        if all(column in values for column in group_columns):
            groups[tuple(values[column] for column in group_columns)].append(index)

    filled_by_column = Counter()
    row_fill_counts = [0] * len(result)
    rows_with_donors = 0
    ambiguous_cells = 0
    for peers in groups.values():
        if len(peers) < 2:
            continue
        for index in peers:
            values = observed[index]
            donors = []
            for peer in peers:
                if peer == index:
                    continue
                other = observed[peer]
                common = values.keys() & other.keys()
                if len(common) >= min_common and all(
                    math.isclose(values[column], other[column], rel_tol=rtol, abs_tol=atol)
                    for column in common
                ):
                    donors.append(peer)
            if not donors:
                continue
            rows_with_donors += 1
            for column in numeric:
                if column in values:
                    continue
                available = [
                    observed[peer][column]
                    for peer in donors
                    if column in observed[peer]
                ]
                if not available:
                    continue
                first = available[0]
                if all(
                    math.isclose(first, value, rel_tol=rtol, abs_tol=atol)
                    for value in available[1:]
                ):
                    result[index][column] = first
                    filled_by_column[column] += 1
                    row_fill_counts[index] += 1
                else:
                    ambiguous_cells += 1

    n_missing = len(result) * len(numeric) - sum(map(len, observed))
    n_filled = sum(row_fill_counts)
    n_rows_filled = sum(count > 0 for count in row_fill_counts)
    statistics = {
        "n_rows": len(result),
        "n_numeric_columns": len(numeric),
        "n_missing_before": n_missing,
        "n_missing_after": n_missing - n_filled,
        "n_filled": n_filled,
        "missing_fraction_recovered": n_filled / n_missing if n_missing else 0.0,
        "rows_with_donors": rows_with_donors,
        "n_rows_filled": n_rows_filled,
        "row_fraction_recovered": n_rows_filled / len(result),
        "ambiguous_cells_skipped": ambiguous_cells,
        "filled_by_column": dict(filled_by_column),
        "row_fill_counts": row_fill_counts,
    }
    return result, statistics


def fill_missing_values(frame, **kwargs):
    records, statistics = fill_missing_rows(frame.to_dict(orient="records"), **kwargs)
    result = frame.copy()
    for column in statistics.get("filled_by_column", {}):
        result[column] = [row.get(column) for row in records]
    return result, statistics
