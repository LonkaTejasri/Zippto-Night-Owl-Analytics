
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# PAGE SETTINGS
st.set_page_config(
    page_title="Zippto Night Owl | Business Dashboard",
    page_icon="🌙",
    layout="wide"
)

# TITLE
st.title("🌙 Zippto Night Owl — Business Performance")
st.caption("Night delivery performance | 00:00–04:00 IST | Analysis across 16 weeks")

# KEY PERFORMANCE INDICATORS
kpis = [
    ("Clean delivered orders", "316,981"),
    ("Night orders since launch", "29,343"),
    ("Night order share", "16.89%"),
    ("Day AOV", "₹575.30"),
    ("Night AOV", "₹475.08"),
    ("Day on-time rate", "66.58%"),
    ("Night on-time rate", "80.31%"),
    ("Day contribution / order", "₹94.88"),
    ("Night contribution / order", "−₹24.36"),
]

cols = st.columns(3)

for i, (label, value) in enumerate(kpis):
    with cols[i % 3]:
        st.metric(label, value)

st.warning(
    "Key finding: Night delivery has a stronger on-time rate, "
    "but estimated contribution margin is negative. "
    "Evaluate city-level economics before expanding night operations."
)

# DATA FOLDER
OUTPUT_DIR = Path(__file__).parent / "zippto_outputs"

# AVAILABLE DATASETS
datasets = {
    "Orders dashboard data": "dashboard_orders_since_launch.csv",
    "Net GMV by city": "net_gmv_by_city.csv",
    "Night contribution by city": "night_contribution_by_city.csv",
    "AOV night vs day": "aov_night_day.csv",
    "Contribution margin night vs day": "contribution_margin_night_day.csv",
    "On-time delivery night vs day": "on_time_night_day.csv",
    "Refund rate night vs day": "refund_rate_night_day.csv",
    "Night repeat rate": "night_repeat_rate.csv",
    "Weekly night trend": "night_weekly_trend.csv",
    "Experiment summary": "experiment_summary.csv",
    "Data quality summary": "data_quality_summary.csv",
    "12-question answer table": "12_question_answer_table.csv",
}

# LOAD DATASET
def read_dataset(filename):
    path = OUTPUT_DIR / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {filename}: {exc}")
        return None

# AUTOMATIC CHART
def show_auto_chart(df, title):
    if df is None or df.empty:
        return

    numeric = df.select_dtypes(include="number").columns.tolist()
    non_numeric = [c for c in df.columns if c not in numeric]

    if numeric and non_numeric:
        x = non_numeric[0]
        y = numeric[0]

        chart_df = df[[x, y]].dropna().head(100)

        if not chart_df.empty:
            fig = px.bar(
                chart_df,
                x=x,
                y=y,
                title=title,
                text_auto=".2s"
            )
            st.plotly_chart(fig, use_container_width=True)

    elif len(numeric) >= 2:
        fig = px.scatter(
            df,
            x=numeric[0],
            y=numeric[1],
            title=title
        )
        st.plotly_chart(fig, use_container_width=True)


# WEEK FILTER
st.subheader("📅 Weekly Performance")

weekly_df = read_dataset("night_weekly_trend.csv")

if weekly_df is not None and not weekly_df.empty:
    week_column = weekly_df.columns[0]

    weeks = (
        ["All Weeks"]
        + weekly_df[week_column].dropna().astype(str).unique().tolist()
    )

    selected_week = st.selectbox(
        "Select Week",
        weeks,
        key="week_filter"
    )

    if selected_week == "All Weeks":
        filtered_weekly_df = weekly_df
    else:
        filtered_weekly_df = weekly_df[
            weekly_df[week_column].astype(str) == selected_week
        ]

    st.dataframe(
        filtered_weekly_df,
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("Weekly trend data is not available.")


# CITY FILTER
st.subheader("🏙️ City Performance")

city_df = read_dataset("net_gmv_by_city.csv")

if city_df is not None and not city_df.empty:
    city_column = city_df.columns[0]

    cities = (
        ["All Cities"]
        + city_df[city_column].dropna().astype(str).unique().tolist()
    )

    selected_city = st.selectbox(
        "Select City",
        cities,
        key="city_filter"
    )

    if selected_city == "All Cities":
        filtered_city_df = city_df
    else:
        filtered_city_df = city_df[
            city_df[city_column].astype(str) == selected_city
        ]

    st.dataframe(
        filtered_city_df,
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("City data is not available.")


# BUSINESS ANALYSIS CHARTS
st.subheader("📊 Business Analysis")

left, right = st.columns(2)

with left:
    city_chart_df = read_dataset("net_gmv_by_city.csv")

    if city_chart_df is not None:
        show_auto_chart(city_chart_df, "Net GMV by City")

with right:
    margin_df = read_dataset("night_contribution_by_city.csv")

    if margin_df is not None:
        show_auto_chart(margin_df, "Night Contribution by City")


# PROJECT OUTPUT TABLES
st.subheader("📁 Project Output Tables")

available = []

for label, filename in datasets.items():
    df = read_dataset(filename)

    if df is not None:
        available.append((label, filename, df))

if available:
    labels = [item[0] for item in available]

    selected_table = st.selectbox(
        "Choose an Analysis Table",
        labels,
        key="table_filter"
    )

    chosen = next(
        item for item in available
        if item[0] == selected_table
    )

    st.dataframe(
        chosen[2],
        use_container_width=True,
        hide_index=True
    )

    show_auto_chart(chosen[2], selected_table)

else:
    st.error(
        "No project output CSV files were found. "
        "Check that the zippto_outputs folder is in the repository."
    )


# EXPERIMENT INTERPRETATION
st.subheader("🧪 Experiment Interpretation")

st.write(
    "The free-delivery group recorded approximately 14.85% more "
    "night orders per assigned user than control in the current output. "
    "Statistical significance has not yet been validated. "
    "Treat this as a directional result, not proof of causal impact."
)

# METHODOLOGY
st.caption(
    "Methodology: Results are based on the supplied project datasets "
    "and cost assumptions. Contribution margin includes the provided "
    "gross-margin, delivery-fee, packaging, rider, and night-store cost inputs. "
    "Figures are estimates and depend on cleaning and allocation rules."
)
