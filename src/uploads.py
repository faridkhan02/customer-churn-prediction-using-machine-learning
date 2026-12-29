"""Read the planner's Telco CSV without guessing missing model inputs."""
import csv
import io
import re

import pandas as pd

from src.features import CATEGORICAL, NUMBERS, RAW_COLUMNS

COLUMNS = ["customerID", *RAW_COLUMNS]


def _key(name):
    return re.sub(r"[\s_-]+", "", name).casefold()


_NAMES = {_key(name): name for name in COLUMNS}
_NAMES.update(tenuremonths="tenure", tenureinmonths="tenure", monthlycharge="MonthlyCharges")


def read_customers(content, reference):
    try:
        text = content.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        raise ValueError("Save the spreadsheet as CSV UTF-8 and upload it again.") from None
    if not text:
        raise ValueError("The CSV is empty. Include a header and at least one customer.")
    first = text.split("\n", 1)[0].strip()
    separators = ",;\t|"
    if len(first) == 5 and first[:4].lower() == "sep=" and first[4] in separators:
        text = text.partition("\n")[2]
        first = text.split("\n", 1)[0]
    sep = max(separators, key=first.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True)
    try:
        header = next(reader, [])
        positions = {}
        for index, title in enumerate(header):
            name = _NAMES.get(_key(title))
            if name:
                if name in positions:
                    raise ValueError(f"Two columns match {name}. Keep only one.")
                positions[name] = index
        missing = [name for name in COLUMNS if name not in positions]
        if missing:
            raise ValueError("This model needs Telco customer records. Missing columns: "
                             + ", ".join(missing))
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Check line {reader.line_num}. Its column count differs from the header.")
            records.append([row[positions[name]].strip() for name in COLUMNS])
    except csv.Error:
        raise ValueError(f"Check the CSV quoting near line {reader.line_num}.") from None

    rows = pd.DataFrame(records, columns=COLUMNS)
    if rows.empty:
        raise ValueError("Add at least one customer below the header.")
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
