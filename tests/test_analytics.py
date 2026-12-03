import pandas as pd
import pytest

from src.analytics import add_derived_fields, calculate_kpis, churn_rate
from src.data import validate_dataset


@pytest.fixture
def sample():
    return pd.DataFrame(
        {
            "CustomerId": ["1", "2", "3", "4"],
            "Surname": ["A", "B", "C", "D"],
            "CreditScore": [700, 650, 600, 800],
            "Geography": ["France", "Spain", "Germany", "France"],
            "Gender": ["Male", "Female", "Male", "Female"],
            "Age": [30, 45, 55, 25],
            "Tenure": [3, 5, 8, 2],
            "Balance": [100000, 50000, 200000, 15000],
            "NumOfProducts": [2, 1, 3, 1],
            "HasCrCard": [1, 1, 0, 0],
            "IsActiveMember": [1, 0, 0, 1],
            "EstimatedSalary": [90000, 50000, 180000, 40000],
            "Exited": [0, 1, 1, 0],
        }
    )


def test_validation_accepts_required_data(sample):
    validated, warnings = validate_dataset(sample)
    assert len(validated) == 4
    assert not warnings


def test_validation_rejects_missing_columns(sample):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(sample.drop(columns=["Exited"]))


def test_derived_profile_and_relationship_strength(sample):
    validated, _ = validate_dataset(sample)
    derived, balance_threshold = add_derived_fields(validated)
    assert balance_threshold == 125000
    assert "Active engaged" in derived["EngagementProfile"].values
    assert derived["RelationshipStrength"].between(0, 100).all()


def test_churn_rate(sample):
    assert churn_rate(sample) == 0.5


def test_kpi_calculation(sample):
    derived, _ = add_derived_fields(validate_dataset(sample)[0])
    kpis = calculate_kpis(derived)
    assert set(kpis) == {
        "engagement_retention_ratio",
        "product_depth_index",
        "high_balance_disengagement_rate",
        "credit_card_stickiness_score",
        "average_relationship_strength",
    }
