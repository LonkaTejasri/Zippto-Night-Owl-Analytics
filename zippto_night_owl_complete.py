"""
ZIPTTO NIGHT OWL — COMPLETE ANALYSIS
Run from the folder containing this script and the extracted dataset files:
    python zippto_night_owl_complete.py

Required files in the same folder:
orders.csv, customers.csv, stores.csv, riders.csv,
experiment_assignment.csv, cost_sheet.json, cost_rider_by_hour.csv

Outputs are saved in ./zippto_outputs/
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "zippto_outputs"
OUT_DIR.mkdir(exist_ok=True)

LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
NIGHT_HOURS = set([0, 1, 2, 3])
CITY_MAP = {
    "bangalore": "Bengaluru", "blr": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "mumbai": "Mumbai",
    "gurgaon": "Gurugram", "gurugram": "Gurugram",
    "hyd": "Hyderabad", "hyderabad": "Hyderabad",
}

def read_csv(name):
    path = BASE_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name}. Extract the original ZIP and place this script "
            "in the same folder as all CSV and JSON files."
        )
    return pd.read_csv(path)

def standardize_city(series):
    cleaned = series.astype("string").str.strip().str.lower()
    mapped = cleaned.map(CITY_MAP)
    if mapped.isna().any():
        unknown = sorted(cleaned[mapped.isna()].dropna().unique().tolist())
        raise ValueError(f"Unmapped city values found: {unknown}")
    return mapped

def convert_created_at_to_ist(frame):
    """App timestamps are naive IST; legacy_pos timestamps are UTC (Z)."""
    frame = frame.copy()
    converted = pd.Series(index=frame.index, dtype="object")
    app_mask = frame["source_system"].eq("app")
    legacy_mask = frame["source_system"].eq("legacy_pos")
    converted.loc[app_mask] = (
        pd.to_datetime(frame.loc[app_mask, "created_at"], errors="coerce")
          .dt.tz_localize("Asia/Kolkata")
    )
    converted.loc[legacy_mask] = (
        pd.to_datetime(frame.loc[legacy_mask, "created_at"], utc=True, errors="coerce")
          .dt.tz_convert("Asia/Kolkata")
    )
    other_mask = ~(app_mask | legacy_mask)
    if other_mask.any():
        raise ValueError("Unexpected source_system value(s): " +
                         str(frame.loc[other_mask, "source_system"].unique().tolist()))
    if converted.isna().any():
        raise ValueError("Some created_at values could not be parsed.")
    frame["created_at"] = pd.to_datetime(converted.tolist(), utc=True).tz_convert("Asia/Kolkata")
    return frame

def mean_ci_bootstrap(values, n_boot=4000, seed=42):
    """Percentile 95% CI for a mean; reproducible."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(x, size=len(x), replace=True).mean()
    return tuple(np.quantile(means, [0.025, 0.975]))

def diff_ci_bootstrap(treatment, control, n_boot=4000, seed=42):
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(t, size=len(t), replace=True).mean() - rng.choice(c, size=len(c), replace=True).mean()
    return tuple(np.quantile(diffs, [0.025, 0.975]))

def save_csv(df, filename):
    df.to_csv(OUT_DIR / filename, index=False)

def main():
    print("\n========== ZIPTTO NIGHT OWL COMPLETE ANALYSIS ==========")
    # 1. Load all supplied source files
    raw = read_csv("orders.csv")
    customers = read_csv("customers.csv")
    stores = read_csv("stores.csv")
    riders = read_csv("riders.csv")
    assignment = read_csv("experiment_assignment.csv")
    rider_costs = read_csv("cost_rider_by_hour.csv")
    with open(BASE_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    raw_rows = len(raw)
    raw_utc_rows = raw["created_at"].astype(str).str.endswith("Z").sum()
    exact_duplicate_rows = int(raw.duplicated().sum())

    # 2. Remove raw exact duplicates first, then normalize timestamps/cities.
    # This preserves the assignment's raw exact-duplicate count separately.
    raw_dedup = raw.drop_duplicates().copy()
    exact_removed = len(raw) - len(raw_dedup)
    orders = convert_created_at_to_ist(raw_dedup)
    orders["city"] = standardize_city(orders["city"])

    # Remove duplicate representations that differ only by source_system
    # (app vs legacy POS) after timestamp/city normalization.
    after_exact = orders.copy()
    duplicate_columns = [c for c in after_exact.columns if c != "source_system"]
    after_representation = after_exact.drop_duplicates(subset=duplicate_columns).copy()
    representation_removed = len(after_exact) - len(after_representation)
    total_duplicate_rows_removed = exact_removed + representation_removed

    # Keep non-test orders; refunds and cancellations remain available separately.
    clean = after_representation.loc[~after_representation["is_test"].astype(bool)].copy()
    delivered = clean.loc[clean["status"].eq("DELIVERED")].copy()
    refunds = clean.loc[clean["status"].eq("REFUNDED")].copy()
    cancelled = clean.loc[clean["status"].eq("CANCELLED")].copy()

    # Night/day labels for all delivered orders
    delivered["hour"] = delivered["created_at"].dt.hour
    delivered["order_date"] = delivered["created_at"].dt.date
    delivered["time_period"] = np.where(delivered["hour"].isin(NIGHT_HOURS), "Night", "Day")
    launch = delivered.loc[delivered["created_at"] >= LAUNCH_TS].copy()

    # Use each delivered order as the parent record for its refund(s).
    # Refund IDs are suffixed with -R; their timestamp is not used to classify
    # the original purchase's night/day or launch cohort.
    delivered["base_order_id"] = delivered["order_id"].astype(str).str.replace(r"-R$", "", regex=True)
    launch["base_order_id"] = launch["order_id"].astype(str).str.replace(r"-R$", "", regex=True)
    refunds["base_order_id"] = refunds["order_id"].astype(str).str.replace(r"-R$", "", regex=True)

    # Data quality summary
    dq = pd.DataFrame([
        ["Raw order rows", raw_rows],
        ["Raw rows stamped UTC (Z)", int(raw_utc_rows)],
        ["Exact duplicate rows removed", int(exact_removed)],
        ["Duplicate representations removed after normalization", int(representation_removed)],
        ["Total duplicate rows removed", int(total_duplicate_rows_removed)],
        ["Test rows removed after deduplication", int(len(after_representation) - len(clean))],
        ["Cleaned delivered orders (all weeks)", int(len(delivered))],
        ["Refund records retained separately", int(len(refunds))],
        ["Cancelled records retained separately", int(len(cancelled))],
        ["Cleaned order rows remaining", int(len(clean))],
    ], columns=["data_quality_metric", "value"])
    save_csv(dq, "data_quality_summary.csv")

    # Q1: cleaned delivered orders, all 16 weeks
    q1 = int(len(delivered))

    # Q2: net GMV by city since launch; refund amount attached to original delivered order
    delivered_launch = launch.copy()
    refund_parent = refunds.merge(
        delivered[["base_order_id", "city", "created_at", "time_period"]],
        on="base_order_id", how="inner", suffixes=("_refund", "_order")
    )
    refund_parent = refund_parent.loc[refund_parent["created_at_order"] >= LAUNCH_TS].copy()
    city_gross = delivered_launch.groupby("city")["gmv"].sum()
    city_refund = refund_parent.groupby("city_order")["gmv"].sum()
    city_net = pd.concat([city_gross.rename("delivered_gmv"),
                          city_refund.rename("refund_gmv")], axis=1).fillna(0)
    city_net.index.name = "city"
    city_net["net_gmv"] = city_net["delivered_gmv"] + city_net["refund_gmv"]
    city_net = city_net.sort_values("net_gmv", ascending=False).reset_index()
    city_net["rank"] = np.arange(1, len(city_net) + 1)
    save_csv(city_net, "net_gmv_by_city.csv")

    # Q3 and Q4: night share and AOV (GMV per delivered order)
    night_launch = launch.loc[launch["time_period"].eq("Night")].copy()
    day_launch = launch.loc[launch["time_period"].eq("Day")].copy()
    q3_night_share = len(night_launch) / len(launch) * 100 if len(launch) else np.nan
    q4_aov = launch.groupby("time_period")["gmv"].mean().rename("aov_gmv").reset_index()
    save_csv(q4_aov, "aov_night_day.csv")

    # Q5: on-time delivery %
    launch["on_time"] = launch["delivered_minutes"] <= launch["promised_minutes"]
    q5 = launch.groupby("time_period")["on_time"].mean().mul(100).rename("on_time_pct").reset_index()
    save_csv(q5, "on_time_night_day.csv")

    # Q6/Q7: contribution margin
    # Revenue = 22% * (GMV - discount) + delivery fee.
    # Variable contribution = revenue - rider cost - packaging.
    # Night store fixed costs are deducted at city level for every night from
    # launch through the final calendar date in the source data, even if a
    # night-enabled store had zero orders that night.
    gross_margin_rate = float(cost_sheet["gross_margin_on_goods"])
    packaging_cost = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    rider_cost_map = rider_costs.set_index("hour")["rider_cost_per_order"].to_dict()

    launch["rider_cost"] = launch["hour"].map(rider_cost_map)
    if launch["rider_cost"].isna().any():
        raise ValueError("Rider cost table does not cover every order hour.")
    launch["net_revenue_before_refunds"] = (
        gross_margin_rate * (launch["gmv"] - launch["discount"]) + launch["delivery_fee"]
    )
    launch["variable_contribution"] = (
        launch["net_revenue_before_refunds"] - launch["rider_cost"] - packaging_cost
    )

    # Night refund adjustments: reduce contribution by the gross-margin share
    # of refunded GMV, attributed to the original delivered order's time band.
    refund_parent["refund_revenue_impact"] = gross_margin_rate * refund_parent["gmv"]
    refund_impact_by_order = refund_parent.groupby("base_order_id")["refund_revenue_impact"].sum()
    launch["refund_revenue_impact"] = launch["base_order_id"].map(refund_impact_by_order).fillna(0.0)
    launch["variable_contribution_after_refunds"] = (
        launch["variable_contribution"] + launch["refund_revenue_impact"]
    )

    last_date = launch["created_at"].max().date()
    night_dates = pd.date_range(LAUNCH_TS.date(), pd.Timestamp(last_date), freq="D")
    stores["city"] = standardize_city(stores["city"])
    night_enabled_by_city = stores.loc[stores["night_enabled"]].groupby("city")["store_id"].nunique()
    fixed_cost_by_city = night_enabled_by_city * len(night_dates) * night_store_cost

    night_city_orders = night_launch.groupby("city")["order_id"].nunique()
    night_city_variable = launch.loc[launch["time_period"].eq("Night")].groupby("city")["variable_contribution_after_refunds"].sum()
    city_cm = pd.concat([night_city_orders.rename("night_orders"),
                         night_city_variable.rename("night_variable_contribution"),
                         fixed_cost_by_city.rename("night_store_fixed_cost")], axis=1).fillna(0)
    city_cm["night_total_contribution"] = city_cm["night_variable_contribution"] - city_cm["night_store_fixed_cost"]
    city_cm["night_contribution_margin_per_order"] = (
        city_cm["night_total_contribution"] / city_cm["night_orders"].replace(0, np.nan)
    )
    city_cm = city_cm.reset_index()
    save_csv(city_cm, "night_contribution_by_city.csv")
    # Allocate the full city fixed-cost pool across that city's night orders.
    city_fixed_per_order = (fixed_cost_by_city / night_city_orders.replace(0, np.nan)).to_dict()

    total_night_fixed_cost = float(fixed_cost_by_city.sum())
    cm_rows = []
    for period in ["Night", "Day"]:
        part = launch.loc[launch["time_period"].eq(period)]
        fixed = total_night_fixed_cost if period == "Night" else 0.0
        total_cm = part["variable_contribution_after_refunds"].sum() - fixed
        cm_rows.append({
            "time_period": period,
            "orders": int(len(part)),
            "variable_contribution_after_refunds": float(part["variable_contribution_after_refunds"].sum()),
            "night_store_fixed_cost_allocated": fixed,
            "total_contribution": float(total_cm),
            "contribution_margin_per_order": float(total_cm / len(part)) if len(part) else np.nan
        })
    cm_summary = pd.DataFrame(cm_rows)
    save_csv(cm_summary, "contribution_margin_night_day.csv")
    q7 = city_cm.sort_values("night_contribution_margin_per_order").iloc[0]["city"]

    # Q8: night repeat rate
    night_customer_counts = night_launch.groupby("customer_id")["order_id"].nunique()
    q8_repeat_rate = (night_customer_counts.ge(2).sum() / len(night_customer_counts) * 100
                      if len(night_customer_counts) else np.nan)
    repeat_summary = pd.DataFrame([{
        "customers_with_1plus_night_orders": int(len(night_customer_counts)),
        "customers_with_2plus_night_orders": int(night_customer_counts.ge(2).sum()),
        "night_repeat_rate_pct": q8_repeat_rate
    }])
    save_csv(repeat_summary, "night_repeat_rate.csv")

    # Q9: refund rate = absolute refunded GMV / delivered GMV, by original order time band
    refund_parent["time_period"] = refund_parent["time_period"]
    refund_by_period = refund_parent.groupby("time_period")["gmv"].sum().abs()
    delivered_gmv_by_period = launch.groupby("time_period")["gmv"].sum()
    refund_rate = pd.concat([delivered_gmv_by_period.rename("delivered_gmv"),
                             refund_by_period.rename("refunded_gmv")], axis=1).fillna(0)
    refund_rate["refund_rate_pct"] = (
        refund_rate["refunded_gmv"] / refund_rate["delivered_gmv"].replace(0, np.nan) * 100
    )
    refund_rate = refund_rate.reset_index()
    save_csv(refund_rate, "refund_rate_night_day.csv")

    # Q10/Q11
    q10 = int(total_duplicate_rows_removed)
    q11 = int(raw_utc_rows)

    # Q12: randomized experiment, unit = assigned customer
    assignment = assignment.drop_duplicates(subset=["customer_id"]).copy()
    assignment["experiment_group"] = assignment["experiment_group"].astype(str).str.strip().str.lower()
    assigned_users = assignment[["customer_id", "experiment_group"]].copy()
    night_user_orders = night_launch.groupby("customer_id")["order_id"].nunique().rename("night_orders")
    user_level = assigned_users.merge(night_user_orders, on="customer_id", how="left")
    user_level["night_orders"] = user_level["night_orders"].fillna(0).astype(int)
    user_level["converted_night"] = user_level["night_orders"].gt(0)
    save_csv(user_level, "experiment_user_level.csv")

    exp_rows = []
    for group in ["free_delivery", "control"]:
        x = user_level.loc[user_level["experiment_group"].eq(group)]
        exp_rows.append({
            "experiment_group": group,
            "assigned_users": int(len(x)),
            "users_with_1plus_night_order": int(x["converted_night"].sum()),
            "night_conversion_pct": float(x["converted_night"].mean() * 100) if len(x) else np.nan,
            "night_orders": int(x["night_orders"].sum()),
            "night_orders_per_assigned_user": float(x["night_orders"].mean()) if len(x) else np.nan,
        })
    exp_summary = pd.DataFrame(exp_rows)
    if set(exp_summary["experiment_group"]) >= {"free_delivery", "control"}:
        treat = user_level.loc[user_level["experiment_group"].eq("free_delivery"), "night_orders"].values
        control = user_level.loc[user_level["experiment_group"].eq("control"), "night_orders"].values
        t_mean, c_mean = treat.mean(), control.mean()
        lift = ((t_mean - c_mean) / c_mean * 100) if c_mean else np.nan
        ci_low, ci_high = diff_ci_bootstrap(treat, control)
        exp_summary["orders_per_user_difference_vs_control"] = np.where(
            exp_summary["experiment_group"].eq("free_delivery"), t_mean-c_mean, 0.0)
        exp_summary["lift_vs_control_pct"] = np.where(
            exp_summary["experiment_group"].eq("free_delivery"), lift, 0.0)
        exp_summary["difference_95ci_low"] = ci_low
        exp_summary["difference_95ci_high"] = ci_high

        # Additional experiment readout: AOV and contribution margin by group.
        night_for_exp = launch.loc[launch["time_period"].eq("Night")].merge(assigned_users, on="customer_id", how="left").copy()
        night_for_exp["fixed_store_cost_per_order"] = night_for_exp["city"].map(city_fixed_per_order).fillna(0.0)
        night_for_exp["contribution_after_fixed_cost"] = (
            night_for_exp["variable_contribution_after_refunds"] - night_for_exp["fixed_store_cost_per_order"]
        )
        exp_extra = night_for_exp.groupby("experiment_group").agg(
            night_aov_gmv=("gmv", "mean"),
            night_contribution_margin_per_order=("contribution_after_fixed_cost", "mean"),
            night_orders_total=("order_id", "size"),
            converted_customers=("customer_id", "nunique")
        ).reset_index()
        exp_extra["mean_orders_per_converted_user"] = (
            exp_extra["night_orders_total"] / exp_extra["converted_customers"].replace(0, np.nan)
        )
        exp_summary = exp_summary.merge(exp_extra, on="experiment_group", how="left")
        # Welch test for mean night orders per assigned user and two-proportion test for conversion.
        try:
            from scipy.stats import ttest_ind, norm
            p_value = float(ttest_ind(treat, control, equal_var=False, nan_policy="omit").pvalue)
            a = int(user_level.loc[user_level["experiment_group"].eq("free_delivery"), "converted_night"].sum())
            n1 = int(user_level["experiment_group"].eq("free_delivery").sum())
            b = int(user_level.loc[user_level["experiment_group"].eq("control"), "converted_night"].sum())
            n0 = int(user_level["experiment_group"].eq("control").sum())
            pooled = (a+b)/(n1+n0)
            se = np.sqrt(pooled*(1-pooled)*(1/n1+1/n0))
            z = ((a/n1)-(b/n0))/se if se else 0.0
            p_conv = float(2*(1-norm.cdf(abs(z))))
        except Exception:
            p_value, p_conv = np.nan, np.nan
        exp_summary["orders_per_user_welch_p_value"] = p_value
        exp_summary["conversion_two_sided_p_value"] = p_conv
    save_csv(exp_summary, "experiment_summary.csv")

    # Randomization balance by city using customer dimension
    customers["city"] = standardize_city(customers["city"])
    balance = assigned_users.merge(customers[["customer_id", "city"]], on="customer_id", how="left")
    balance_table = pd.crosstab(balance["city"], balance["experiment_group"], normalize="columns").reset_index()
    save_csv(balance_table, "experiment_randomization_city_balance.csv")

    # Weekly trend / novelty check
    weekly = night_launch.copy()
    weekly["week_start"] = weekly["created_at"].dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)
    weekly_orders = weekly.groupby(["week_start", "customer_id"]).size().groupby("week_start").agg(
        night_orders="sum", active_customers="count"
    ).reset_index()
    weekly_orders["orders_per_active_customer"] = (
        weekly_orders["night_orders"] / weekly_orders["active_customers"]
    )
    weekly_group = night_launch.merge(assigned_users, on="customer_id", how="left")
    weekly_group["week_start"] = weekly_group["created_at"].dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)
    weekly_exp = weekly_group.groupby(["week_start", "experiment_group"]).agg(
        night_orders=("order_id", "nunique"), assigned_customers_ordering=("customer_id", "nunique")
    ).reset_index()
    assigned_counts = assigned_users.groupby("experiment_group")["customer_id"].nunique()
    weekly_exp["assigned_users"] = weekly_exp["experiment_group"].map(assigned_counts)
    weekly_exp["night_orders_per_assigned_user"] = (
        weekly_exp["night_orders"] / weekly_exp["assigned_users"]
    )
    save_csv(weekly_orders, "night_weekly_trend.csv")
    save_csv(weekly_exp, "experiment_weekly_trend.csv")

    # Dashboard-ready order-level file
    dashboard_cols = [
        "order_id", "customer_id", "store_id", "rider_id", "city", "created_at",
        "hour", "order_date", "time_period", "gmv", "discount", "delivery_fee",
        "promised_minutes", "delivered_minutes", "on_time", "rider_cost",
        "variable_contribution_after_refunds"
    ]
    dashboard = launch.copy()
    dashboard["on_time"] = dashboard["delivered_minutes"] <= dashboard["promised_minutes"]
    save_csv(dashboard[dashboard_cols], "dashboard_orders_since_launch.csv")

    # Answer table with query/definition used and result
    night_cm = cm_summary.loc[cm_summary["time_period"].eq("Night"), "contribution_margin_per_order"].iloc[0]
    day_cm = cm_summary.loc[cm_summary["time_period"].eq("Day"), "contribution_margin_per_order"].iloc[0]
    night_refund = refund_rate.loc[refund_rate["time_period"].eq("Night"), "refund_rate_pct"]
    day_refund = refund_rate.loc[refund_rate["time_period"].eq("Day"), "refund_rate_pct"]
    night_refund = float(night_refund.iloc[0]) if len(night_refund) else np.nan
    day_refund = float(day_refund.iloc[0]) if len(day_refund) else np.nan
    answer_rows = [
        [1, "Count cleaned DELIVERED rows across all 16 weeks", q1, "orders"],
        [2, "Sum delivered GMV plus linked negative REFUNDED GMV by city since 28-Sep-2026 IST", "See net_gmv_by_city.csv", "INR; ranked"],
        [3, "Night delivered orders / all delivered orders since launch * 100", round(q3_night_share, 2), "%"],
        [4, "Mean delivered-order GMV since launch, grouped Night/Day", "See aov_night_day.csv", "INR/order"],
        [5, "Delivered minutes <= promised minutes; mean * 100 by Night/Day", "See on_time_night_day.csv", "%"],
        [6, "22%*(GMV-discount)+delivery fee-rider-packaging-refund impact; subtract all night-enabled store-night fixed costs from Night", f"Night {night_cm:.2f}; Day {day_cm:.2f}", "INR/order"],
        [7, "City with lowest night total contribution after all city night-store fixed costs / city night orders", q7, "city"],
        [8, "Customers with 2+ night orders / customers with 1+ night order since launch * 100", round(q8_repeat_rate, 2), "%"],
        [9, "Absolute linked refunded GMV / delivered GMV by original order Night/Day * 100", f"Night {night_refund:.2f}; Day {day_refund:.2f}", "%"],
        [10, "Exact duplicate rows plus duplicate source representations removed", q10, "rows"],
        [11, "Raw created_at strings ending in Z", q11, "rows"],
        [12, "Night orders / assigned customers; lift=(free_delivery-control)/control*100", "See experiment_summary.csv", "orders/user; % lift"],
    ]
    answers = pd.DataFrame(answer_rows, columns=["question", "query_or_calculation", "answer", "unit"])
    save_csv(answers, "12_question_answer_table.csv")

    # Editable CFO memo starter generated from calculated results.
    top_city = city_net.iloc[0]["city"]
    top_city_net = city_net.iloc[0]["net_gmv"]
    lowest_city_cm = city_cm.sort_values("night_contribution_margin_per_order").iloc[0]
    treat_row = exp_summary.loc[exp_summary["experiment_group"].eq("free_delivery")]
    control_row = exp_summary.loc[exp_summary["experiment_group"].eq("control")]
    if len(treat_row) and len(control_row):
        tr = treat_row.iloc[0]
        cr = control_row.iloc[0]
        experiment_text = (
            f"Free delivery: {tr['night_orders_per_assigned_user']:.3f} night orders per assigned user "
            f"vs control {cr['night_orders_per_assigned_user']:.3f}; lift {lift:.2f}%. "
            f"95% CI for absolute difference: [{ci_low:.3f}, {ci_high:.3f}]. "
            f"Welch p-value: {exp_summary['orders_per_user_welch_p_value'].iloc[0]:.4f}."
        )
    else:
        experiment_text = "Experiment group results unavailable; inspect experiment_summary.csv."
    night_aov_value = float(q4_aov.loc[q4_aov["time_period"].eq("Night"), "aov_gmv"].iloc[0])
    day_aov_value = float(q4_aov.loc[q4_aov["time_period"].eq("Day"), "aov_gmv"].iloc[0])
    memo = f"""ZIPTTO NIGHT OWL - CFO READOUT (DRAFT)
Analysis window: 28 September 2026 through {last_date} (IST)

DEMAND
- Clean delivered orders across all 16 weeks: {q1:,}.
- Delivered orders since launch: {len(launch):,}; night orders: {len(night_launch):,} ({q3_night_share:.2f}%).
- Night AOV: Rs {night_aov_value:.2f}; day AOV: Rs {day_aov_value:.2f}.
- Highest net-GMV city: {top_city} (Rs {top_city_net:,.0f}).

UNIT ECONOMICS
- Night contribution margin/order: Rs {night_cm:.2f}; day: Rs {day_cm:.2f}.
- Most negative night contribution margin/order: {lowest_city_cm['city']} (Rs {lowest_city_cm['night_contribution_margin_per_order']:.2f}).
- Night repeat rate: {q8_repeat_rate:.2f}%.

EXPERIMENT
- {experiment_text}

DATA QUALITY
- Removed duplicate order rows: {q10:,}; excluded test rows after deduplication: {int(len(after_representation)-len(clean)):,}.
- Raw UTC-stamped rows: {q11:,}.

DECISION NOTES
- Night demand is {q3_night_share:.2f}% of delivered orders since launch. Evaluate expansion against fully loaded night-store costs, not demand alone.
- Review city-level night unit economics before expanding capacity; the lowest-margin city is {lowest_city_cm['city']}.
- Treat the experiment result as directional unless confidence intervals and p-values support a reliable effect. Check weekly trend for novelty/fade.
- This is a data-generated draft; validate assumptions and operational context before making staffing or expansion decisions.
"""
    (OUT_DIR / "CFO_memo_draft.txt").write_text(memo, encoding="utf-8")

    # Console results
    print("\n--- CLEANING SUMMARY ---")
    print(dq.to_string(index=False))
    print("\n--- Q2 NET GMV BY CITY ---")
    print(city_net.to_string(index=False))
    print("\n--- Q3 NIGHT ORDER SHARE ---")
    print(f"Night orders: {len(night_launch):,} | Total since launch: {len(launch):,} | Share: {q3_night_share:.2f}%")
    print("\n--- Q4 AOV ---")
    print(q4_aov.to_string(index=False))
    print("\n--- Q5 ON-TIME % ---")
    print(q5.to_string(index=False))
    print("\n--- Q6 CONTRIBUTION MARGIN ---")
    print(cm_summary.to_string(index=False))
    print("\n--- Q7 LOWEST NIGHT CM CITY ---")
    print(city_cm.sort_values("night_contribution_margin_per_order").to_string(index=False))
    print("\n--- Q8 NIGHT REPEAT RATE ---")
    print(repeat_summary.to_string(index=False))
    print("\n--- Q9 REFUND RATE ---")
    print(refund_rate.to_string(index=False))
    print("\n--- Q12 EXPERIMENT ---")
    print(exp_summary.to_string(index=False))
    print("\nAll output files saved in:", OUT_DIR)
    print("Start with 12_question_answer_table.csv and data_quality_summary.csv")

if __name__ == "__main__":
    main()
