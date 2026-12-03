import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import add_derived_fields, calculate_kpis, churn_rate
from src.data import discover_data_files, generate_demo_data, load_dataset, validate_dataset


st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="",
    layout="wide",
)

st.title("Customer Engagement & Retention Intelligence")
st.caption("Behavior-led analytics for engagement, product utilization, and silent-churn risk")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    workspace_files = discover_data_files(ROOT)
    choices = [str(path.relative_to(ROOT)) for path in workspace_files]
    if "European_Bank.csv" in choices:
        choices.remove("European_Bank.csv")
        choices.insert(0, "European_Bank.csv")
    choices.append("Synthetic demo")
    selected = st.selectbox("Workspace dataset", choices)

    st.header("Customer Filters")


try:
    uploaded_bytes = uploaded.getvalue() if uploaded else None
    uploaded_name = uploaded.name if uploaded else None
    df, _ = validate_dataset(
        (
            pd.read_csv(uploaded_bytes)
            if uploaded and uploaded.name.lower().endswith(".csv")
            else pd.read_excel(uploaded_bytes)
        )
        if uploaded
        else (
            load_dataset(ROOT / selected)
            if selected != "Synthetic demo"
            else generate_demo_data()
        )
    )
    df, balance_threshold = add_derived_fields(df)
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

geographies = st.sidebar.multiselect(
    "Geography",
    sorted(df["Geography"].dropna().unique()),
    default=sorted(df["Geography"].dropna().unique()),
)
genders = st.sidebar.multiselect(
    "Gender",
    sorted(df["Gender"].dropna().unique()),
    default=sorted(df["Gender"].dropna().unique()),
)
active_options = st.sidebar.multiselect(
    "Activity",
    options=[0, 1],
    format_func=lambda value: "Active" if value == 1 else "Inactive",
    default=[0, 1],
)
product_range = st.sidebar.slider(
    "Product count",
    int(df["NumOfProducts"].min()),
    int(df["NumOfProducts"].max()),
    (int(df["NumOfProducts"].min()), int(df["NumOfProducts"].max())),
)
balance_range = st.sidebar.slider(
    "Balance",
    float(df["Balance"].min()),
    float(df["Balance"].max()),
    (float(df["Balance"].min()), float(df["Balance"].max())),
)
salary_range = st.sidebar.slider(
    "Estimated salary",
    float(df["EstimatedSalary"].min()),
    float(df["EstimatedSalary"].max()),
    (float(df["EstimatedSalary"].min()), float(df["EstimatedSalary"].max())),
)

filtered = df[
    df["Geography"].isin(geographies)
    & df["Gender"].isin(genders)
    & df["IsActiveMember"].isin(active_options)
    & df["NumOfProducts"].between(*product_range)
    & df["Balance"].between(*balance_range)
    & df["EstimatedSalary"].between(*salary_range)
].copy()

if st.session_state.get("data_warnings"):
    with st.expander("Data quality notices"):
        for warning in st.session_state["data_warnings"]:
            st.warning(warning)

if filtered.empty:
    st.warning("No customers match the current filters.")
    st.stop()

kpis = calculate_kpis(filtered)
overall_churn = churn_rate(filtered)
retained = 1 - overall_churn

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Overall retention", f"{retained:.1%}")
kpi2.metric("Engagement retention ratio", f"{kpis['engagement_retention_ratio']:.2f}x")
kpi3.metric("Product depth index", f"{kpis['product_depth_index']:.1%}")
kpi4.metric("High-balance disengagement", f"{kpis['high_balance_disengagement_rate']:.1%}")
kpi5.metric("Average relationship strength", f"{kpis['average_relationship_strength']:.1f}/100")

overview, products, premium, strength = st.tabs(
    ["Engagement overview", "Product utilization", "At-risk premium", "Retention strength"]
)

with overview:
    left, right = st.columns(2)
    engagement = (
        filtered.groupby(["IsActiveMember", "Exited"], observed=True)
        .size()
        .rename("Customers")
        .reset_index()
    )
    engagement["Activity"] = engagement["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    engagement["Outcome"] = engagement["Exited"].map({1: "Churned", 0: "Retained"})
    fig = px.bar(
        engagement,
        x="Activity",
        y="Customers",
        color="Outcome",
        barmode="stack",
        title="Customer outcomes by activity",
        color_discrete_map={"Retained": "#2A9D8F", "Churned": "#E76F51"},
    )
    left.plotly_chart(fig, use_container_width=True)

    profile = (
        filtered.groupby("EngagementProfile", observed=True)["Exited"]
        .agg(["size", "mean"])
        .reset_index()
        .rename(columns={"size": "Customers", "mean": "ChurnRate"})
    )
    profile["RetentionRate"] = 1 - profile["ChurnRate"]
    fig_profile = px.bar(
        profile,
        x="EngagementProfile",
        y="RetentionRate",
        text_auto=".1%",
        title="Retention rate by engagement profile",
        color="RetentionRate",
        color_continuous_scale="Teal",
    )
    right.plotly_chart(fig_profile, use_container_width=True)

with products:
    left, right = st.columns(2)
    product = (
        filtered.groupby("NumOfProducts", observed=True)["Exited"]
        .agg(["size", "mean"])
        .reset_index()
        .rename(columns={"size": "Customers", "mean": "ChurnRate"})
    )
    product["RetentionRate"] = 1 - product["ChurnRate"]
    fig_products = px.bar(
        product,
        x="NumOfProducts",
        y="RetentionRate",
        text_auto=".1%",
        title="Retention by product count",
        color="RetentionRate",
        color_continuous_scale="Blues",
    )
    left.plotly_chart(fig_products, use_container_width=True)

    card = (
        filtered.groupby(["HasCrCard", "Exited"], observed=True)
        .size()
        .rename("Customers")
        .reset_index()
    )
    card["Card"] = card["HasCrCard"].map({1: "Credit card", 0: "No credit card"})
    card["Outcome"] = card["Exited"].map({1: "Churned", 0: "Retained"})
    fig_card = px.bar(
        card,
        x="Card",
        y="Customers",
        color="Outcome",
        barmode="group",
        title="Credit card ownership and churn",
        color_discrete_map={"Retained": "#2A9D8F", "Churned": "#E76F51"},
    )
    right.plotly_chart(fig_card, use_container_width=True)

    st.caption(
        f"Credit card stickiness score: {kpis['credit_card_stickiness_score']:+.1f} percentage points "
        "(positive means owners retain at a higher rate)."
    )

with premium:
    at_risk = filtered[
        (filtered["IsActiveMember"] == 0)
        & (filtered["Balance"] >= balance_threshold)
    ].copy()

    top_metric, second_metric = st.columns(2)
    top_metric.metric("High-balance disengaged customers", f"{len(at_risk):,}")
    top_metric_rate = churn_rate(at_risk)
    second_metric.metric("At-risk churn rate", f"{top_metric_rate:.1%}")

    if at_risk.empty:
        st.info("No disengaged premium customers match the current filters.")
    else:
        scatter = at_risk.sort_values("Balance", ascending=False).head(500)
        fig_risk = px.scatter(
            scatter,
            x="EstimatedSalary",
            y="Balance",
            color="Exited",
            size="RelationshipStrength",
            hover_data=["CustomerId", "Age", "NumOfProducts", "Geography"],
            title="High-balance / inactive premium customers",
            color_continuous_scale=["#2A9D8F", "#E76F51"],
        )
        st.plotly_chart(fig_risk, use_container_width=True)

        st.subheader("Priority customer list")
        priority_columns = [
            "CustomerId",
            "Age",
            "Geography",
            "Balance",
            "EstimatedSalary",
            "NumOfProducts",
            "RelationshipStrength",
            "Exited",
        ]
        st.dataframe(
            at_risk[priority_columns].sort_values(
                ["RelationshipStrength", "Balance"], ascending=[True, False]
            ),
            use_container_width=True,
            hide_index=True,
        )

with strength:
    strength_summary = (
        filtered.groupby("RelationshipStrength", observed=True)["Exited"]
        .agg(["size", "mean"])
        .reset_index()
        .rename(columns={"size": "Customers", "mean": "ChurnRate"})
    )
    strength_summary["RetentionRate"] = 1 - strength_summary["ChurnRate"]
    fig_strength = px.line(
        strength_summary,
        x="RelationshipStrength",
        y="RetentionRate",
        markers=True,
        title="Retention by relationship strength score",
        color_discrete_sequence=["#457B9D"],
    )
    fig_strength.update_layout(yaxis_tickformat=".0%", xaxis_range=[0, 100])
    st.plotly_chart(fig_strength, use_container_width=True)

    st.markdown(
        """
        **Relationship Strength Index formula:** 60 points for active membership plus
        40 points for product depth (`NumOfProducts / 4`, capped at 4). Scores range from
        0 to 100.
        """
    )
