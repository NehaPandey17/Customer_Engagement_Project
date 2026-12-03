import pandas as pd


def churn_rate(df: pd.DataFrame) -> float:
    return float(df["Exited"].mean()) if len(df) else 0.0


def add_derived_fields(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    data = df.copy()
    balance_threshold = float(data["Balance"].quantile(0.75))
    data["EngagementProfile"] = "Other"
    data.loc[
        (data["IsActiveMember"] == 1) & (data["NumOfProducts"] >= 2),
        "EngagementProfile",
    ] = "Active engaged"
    data.loc[
        (data["IsActiveMember"] == 0) & (data["NumOfProducts"] <= 1),
        "EngagementProfile",
    ] = "Inactive disengaged"
    data.loc[
        (data["IsActiveMember"] == 1) & (data["NumOfProducts"] <= 1),
        "EngagementProfile",
    ] = "Active low-product"
    data.loc[
        (data["IsActiveMember"] == 0) & (data["Balance"] >= balance_threshold),
        "EngagementProfile",
    ] = "Inactive high-balance"

    data["RetentionStatus"] = data["Exited"].map({0: "Retained", 1: "Churned"})
    data["ProductDepth"] = pd.to_numeric(data["NumOfProducts"], errors="coerce").clip(0, 4)
    data["RelationshipStrength"] = (
        60 * data["IsActiveMember"].clip(0, 1)
        + 40 * (data["ProductDepth"] / 4)
    ).round(1)
    return data, balance_threshold


def calculate_kpis(df: pd.DataFrame) -> dict[str, float]:
    active = df[df["IsActiveMember"] == 1]
    inactive = df[df["IsActiveMember"] == 0]
    active_retention = 1 - churn_rate(active)
    inactive_retention = 1 - churn_rate(inactive)
    engagement_ratio = active_retention / inactive_retention if inactive_retention else 0.0

    product_retention = (
        df.groupby("NumOfProducts", observed=True)["Exited"]
        .apply(lambda values: 1 - values.mean())
        .sort_index()
    )
    depth_weights = pd.Series(product_retention.index, index=product_retention.index).clip(0, 4) / 4
    product_depth_index = (
        float((product_retention * depth_weights).sum() / depth_weights.sum())
        if len(product_retention)
        else 0.0
    )

    balance_threshold = float(df["Balance"].quantile(0.75))
    premium_disengaged = df[
        (df["IsActiveMember"] == 0) & (df["Balance"] >= balance_threshold)
    ]
    high_balance_churn = churn_rate(premium_disengaged)

    card_owner = df[df["HasCrCard"] == 1]
    no_card = df[df["HasCrCard"] == 0]
    card_stickiness = (
        (1 - churn_rate(card_owner) - (1 - churn_rate(no_card))) * 100
    )

    return {
        "engagement_retention_ratio": engagement_ratio,
        "product_depth_index": product_depth_index,
        "high_balance_disengagement_rate": high_balance_churn,
        "credit_card_stickiness_score": card_stickiness,
        "average_relationship_strength": float(df["RelationshipStrength"].mean()),
    }
