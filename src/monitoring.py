"""Compare batches against the training split without fitting on incoming data."""
import numpy as np
import pandas as pd

from src.features import NUMBERS, RAW_COLUMNS

MODERATE = 0.10
HIGH = 0.25
MIN_ROWS = 100
FLOOR = 0.0001


def drift_level(psi):
    if psi >= HIGH:
        return "High"
    if psi >= MODERATE:
        return "Moderate"
    return "Stable"


def _numeric_bins(name, reference, current):
    def parse(values):
        numbers = pd.to_numeric(values, errors="coerce").astype(float)
        valid = np.isfinite(numbers) & (numbers >= 0)
        if name == "tenure":
            valid &= numbers.mod(1).eq(0)
        return numbers.where(valid)

    train, batch = parse(reference), parse(current)
    valid = train.dropna()
    if valid.empty:
        raise ValueError(f"No usable training values for {name}.")
    low, high = valid.min(), valid.max()
    if low == high:
        # A constant reference still needs to detect movement in either direction.
        def assign(values):
            return np.where(values < low, 0, np.where(values == low, 1, 2))
        labels = [f"< {low:g}", f"= {low:g}", f"> {low:g}"]
    else:
        cuts = np.unique(np.quantile(valid, np.arange(1, 10) / 10, method="inverted_cdf"))
        cuts = cuts[cuts < high]
        if not len(cuts):
            cuts = np.array([low])

        def assign(values):
            return np.searchsorted(cuts, values, side="left")
        labels = [f"≤ {cuts[0]:g}"]
        labels += [f"({a:g}, {b:g}]" for a, b in zip(cuts, cuts[1:])]
        labels += [f"> {cuts[-1]:g}"]

    def classify(values):
        return pd.Series(assign(values), index=values.index).where(values.notna(), -1)

    return labels, classify(train), classify(batch)


def _category_bins(reference, current):
    # Group unseen labels together so uploads cannot create arbitrary chart categories.
    names = reference.dropna().drop_duplicates()
    if names.empty:
        raise ValueError(f"No usable training values for {reference.name}.")
    labels = dict(zip(names.str.casefold(), names))
    positions = {key: i for i, key in enumerate(labels)}

    def classify(values):
        return values.str.casefold().map(positions).fillna(-1).astype(int)

    return list(labels.values()), classify(reference), classify(current)


def distribution(name, reference, current):
    """Return unsmoothed shares and each bin's contribution to population stability index."""
    train, batch = (s.astype("string").str.strip().replace("", pd.NA)
                    for s in (reference, current))
    numeric = name in NUMBERS
    if numeric:
        labels, ref_codes, codes = _numeric_bins(name, train, batch)
    else:
        labels, ref_codes, codes = _category_bins(train, batch)

    bins = [*range(len(labels)), -1, -2]
    labels.extend(["Invalid" if numeric else "Unseen", "Missing"])

    def shares(indices, values):
        counts = indices.mask(values.isna(), -2).value_counts(normalize=True)
        return counts.reindex(bins, fill_value=0).to_numpy(dtype=float)

    before, after = shares(ref_codes, train), shares(codes, batch)
    # Floor only occupied bins. Equal proportions give PSI zero even for unequal batch sizes.
    present = (before + after) > 0
    p, q = np.maximum([before[present], after[present]], FLOOR)
    p, q = p / p.sum(), q / q.sum()
    detail = pd.DataFrame({"Range": np.array(labels)[present], "Training": before[present],
                           "Current": after[present], "Contribution": (q - p) * np.log(q / p)})
    return detail, before[-1], after[-1], after[-2]


def compare_inputs(training, current):
    """Return ranked feature diagnostics and chart data. Exclude identifiers and labels."""
    if training.empty or not len(current):
        raise ValueError("Both datasets need at least one row.")
    records, charts = [], {}
    for name in RAW_COLUMNS:
        if name not in current:
            records.append({"Feature": name, "Status": "Absent"})
            continue
        chart, base_missing, missing, unexpected = distribution(name, training[name], current[name])
        charts[name] = chart
        psi = chart.Contribution.sum()
        if missing == 1:
            status, psi = "All missing", np.nan
        elif min(len(training), len(current)) < MIN_ROWS:
            status = "Small sample"
        else:
            status = drift_level(psi)
        records.append({"Feature": name, "PSI": psi, "Status": status,
                        "Training missing %": base_missing * 100, "Current missing %": missing * 100,
                        "New or invalid %": unexpected * 100})
    if not charts:
        raise ValueError("No model inputs found. Include at least one Telco field such as "
                         "tenure, MonthlyCharges or Contract.")
    report = pd.DataFrame(records).sort_values("PSI", ascending=False, kind="stable")
    return report.reset_index(drop=True), charts
