"""Read the planner's Telco CSV without guessing missing model inputs."""
import csv
import io
import re

import pandas as pd

from src import config
from src.features import CATEGORICAL, NUMBERS, RAW_COLUMNS

COLUMNS = ["customerID", *RAW_COLUMNS]


def _key(name):
    return re.sub(r"[\s_-]+", "", name).casefold()


_NAMES = {_key(name): name for name in COLUMNS}
_NAMES.update(tenuremonths="tenure", tenureinmonths="tenure", monthlycharge="MonthlyCharges")


def read_table(content):
    if config.PUBLIC_DEMO and len(content) > 2 * 1024 * 1024:
        raise ValueError("For this public demo, use a CSV of 2 MB or less.")
    try:
        text = content.decode("utf-8-sig").strip("\r\n")
    except UnicodeDecodeError:
        raise ValueError("Save the spreadsheet as CSV UTF-8 and upload it again.") from None
    if not text.strip():
        raise ValueError("The CSV is empty. Include a header and at least one data row.")
    first = text.split("\n", 1)[0].strip()
    separators = ",;\t|"
    if len(first) == 5 and first[:4].lower() == "sep=" and first[4] in separators:
        text = text.partition("\n")[2]
        first = text.split("\n", 1)[0]
    # Delimiters inside a quoted heading are part of that heading.
    outside_quotes = re.sub(r'"(?:[^"]|"")*"', '', first)
    sep = max(separators, key=outside_quotes.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True)
    try:
        header = next(reader, [])
        if config.PUBLIC_DEMO and len(header) > 64:
            raise ValueError("The public demo supports up to 64 columns.")
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Check line {reader.line_num}. Its column count differs from the header.")
            if config.PUBLIC_DEMO and len(records) >= 10000:
                raise ValueError("The public demo supports up to 10,000 rows.")
            records.append(row)
    except csv.Error:
        raise ValueError(f"Check the CSV quoting near line {reader.line_num}.") from None

    if not records:
        raise ValueError("Add at least one data row below the header.")
    # Streamlit needs unique labels even when a spreadsheet repeats a heading.
    labels, used = [], set()
    for i, title in enumerate(header, 1):
        base = title or f"Column {i}"
        label = base
        n = 2
        while label in used:
            label = f"{base} ({n})"
            n += 1
        labels.append(label)
        used.add(label)
    table = pd.DataFrame(records, columns=labels)
    table.attrs["header"] = header
    return table


def read_customers(content, reference):
    return customer_rows(read_table(content), reference)


def matching_columns(table, fields):
    """Match the requested input fields while preserving missing and invalid cell values."""
    positions = {}
    for index, title in enumerate(table.attrs.get("header", table.columns)):
        name = _NAMES.get(_key(title))
        if name in fields:
            if name in positions:
                raise ValueError(f"Two columns match {name}. Keep only one.")
            positions[name] = index
    return pd.DataFrame({name: table.iloc[:, i].str.strip() for name, i in positions.items()},
                        index=table.index)


def customer_rows(table, reference):
    rows = matching_columns(table, COLUMNS)
    missing = [name for name in COLUMNS if name not in rows]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    rows = rows[COLUMNS]
    if rows.customerID.duplicated().any() or rows.customerID.str.contains(r"^[=+@-]|^$").any():
        raise ValueError("Provide unique, nonempty, plain-text customer IDs.")
    for col in NUMBERS:
        if col == "TotalCharges":
            rows.loc[rows.tenure.eq(0) & rows[col].eq(""), col] = "0"
        values = pd.to_numeric(rows[col], errors="coerce")
        invalid = ~values.between(0, float("inf"), inclusive="left")
        if col == "tenure":
            invalid |= values.mod(1).ne(0)
        if invalid.any():
            hint = "whole months" if col == "tenure" else "a number"
            raise ValueError(f"Check {col} for customer row {invalid.idxmax()+1}. Enter {hint} of zero or more.")
        rows[col] = values.astype(int) if col == "tenure" else values
    for col in CATEGORICAL:
        options = {v.casefold(): v for v in reference[col].unique()}
        rows[col] = rows[col].str.casefold().map(options)
        invalid = rows[col].isna()
        if invalid.any():
            raise ValueError(f"Check {col} for customer row {invalid.idxmax()+1}. Choose from "
                             + ", ".join(options.values()) + ".")
    return rows
