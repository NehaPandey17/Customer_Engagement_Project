from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
]


def discover_data_files(workspace: Path) -> list[Path]:
    return sorted(
        path
        for path in workspace.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".csv", ".xlsx", ".xls"}
        and "venv" not in path.parts
    )


def validate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = df.copy()
    warnings: list[str] = []

    numeric_columns = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "EstimatedSalary",
        "Exited",
        "HasCrCard",
        "IsActiveMember",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    invalid_binary = {}
    for column in ("Exited", "HasCrCard", "IsActiveMember"):
        invalid = ~data[column].dropna().isin([0, 1])
        if invalid.any():
            invalid_binary[column] = int(invalid.sum())
            data.loc[~data[column].isin([0, 1]), column] = np.nan

    if invalid_binary:
        warnings.append(
            "Non-binary values replaced with missing values: "
            + ", ".join(f"{name}={count}" for name, count in invalid_binary.items())
        )

    before = len(data)
    data = data.dropna(subset=["Exited", "HasCrCard", "IsActiveMember"])
    removed = before - len(data)
    if removed:
        warnings.append(f"Dropped {removed} row(s) with missing or invalid churn/indicator values.")

    data["Exited"] = data["Exited"].astype(int)
    data["HasCrCard"] = data["HasCrCard"].astype(int)
    data["IsActiveMember"] = data["IsActiveMember"].astype(int)
    data["NumOfProducts"] = data["NumOfProducts"].clip(lower=0)
    data["Balance"] = data["Balance"].clip(lower=0)
    data["EstimatedSalary"] = data["EstimatedSalary"].clip(lower=0)
    data["CustomerId"] = data["CustomerId"].astype(str)

    duplicates = int(data["CustomerId"].duplicated().sum())
    if duplicates:
        warnings.append(f"Found {duplicates} duplicate customer IDs.")

    return data, warnings


def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Unsupported dataset format.")


def generate_demo_data(rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer_ids = np.arange(100001, 100001 + rows)
    surnames = rng.choice(
        ["Martin", "Brown", "Wilson", "Garcia", "Miller", "Dubois", "Taylor", "Clark"],
        size=rows,
    )
    geography = rng.choice(["France", "Spain", "Germany"], size=rows, p=[0.48, 0.26, 0.26])
    gender = rng.choice(["Male", "Female"], size=rows)
    age = np.clip(rng.normal(39, 11, rows).round().astype(int), 18, 92)
    tenure = rng.integers(0, 11, rows)
    salary = np.round(np.clip(rng.lognormal(10.8, 0.55, rows), 10000, 250000), 2)
    balance = np.where(
        rng.random(rows) < 0.18,
        0,
        np.round(rng.normal(62000, 42000, rows).clip(0, 220000), 2),
    )
    credit_score = np.clip(rng.normal(650, 95, rows).round().astype(int), 350, 850)
    active = (rng.random(rows) < 0.56).astype(int)
    products = np.clip(
        np.random.default_rng(seed + 1).poisson(
            1.35 + 0.18 * active - 0.000002 * np.maximum(balance - 100000, 0),
            rows,
        )
        + 1,
        1,
        4,
    )
    card = (rng.random(rows) < 0.72).astype(int)

    risk = (
        -1.2
        + 0.015 * (age - 39)
        + 0.75 * (1 - active)
        + 0.45 * (products == 1)
        + 0.30 * (products >= 3)
        + 0.35 * (geography == "Germany")
        - 0.000003 * salary
    )
    churn_probability = 1 / (1 + np.exp(-risk))
    churned = (rng.random(rows) < churn_probability).astype(int)

    return pd.DataFrame(
        {
            "CustomerId": customer_ids,
            "Surname": surnames,
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": card,
            "IsActiveMember": active,
            "EstimatedSalary": salary,
            "Exited": churned,
        }
    )
