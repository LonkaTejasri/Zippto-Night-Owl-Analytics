import pandas as pd
import numpy as np

# Load dataset
orders = pd.read_csv("orders.csv")

# Basic information
print("\n--- DATASET SHAPE ---")
print(orders.shape)

print("\n--- COLUMN NAMES ---")
print(orders.columns.tolist())

print("\n--- DATA TYPES ---")
print(orders.dtypes)

print("\n--- MISSING VALUES ---")
print(orders.isnull().sum())

print("\n--- ORDER STATUS ---")
print(orders["status"].value_counts())

print("\n--- CITY NAMES ---")
print(orders["city"].value_counts())
# DATA QUALITY INVESTIGATION

print("\n--- DUPLICATE CHECK ---")

print("Exact duplicate rows:", orders.duplicated().sum())

print("Duplicate order IDs:", orders["order_id"].duplicated().sum())


print("\n--- TEST ORDERS ---")

print(orders["is_test"].value_counts())


print("\n--- UTC TIMESTAMP CHECK ---")

utc_count = orders["created_at"].astype(str).str.endswith("Z").sum()

print("UTC timestamps:", utc_count)


print("\n--- CITY SPELLING CHECK ---")

print(orders["city"].value_counts())


print("\n--- SOURCE SYSTEM CHECK ---")

print(orders["source_system"].value_counts())
print("\n--- DUPLICATE CHECK ---")

print("Exact duplicate rows:", orders.duplicated().sum())

print("Duplicate order IDs:", orders["order_id"].duplicated().sum())


print("\n--- TEST ORDERS ---")

print(orders["is_test"].value_counts())


print("\n--- UTC TIMESTAMP CHECK ---")

utc_count = orders["created_at"].astype(str).str.endswith("Z").sum()

print("UTC timestamps:", utc_count)


print("\n--- SOURCE SYSTEM CHECK ---")

print(orders["source_system"].value_counts())
print("\n--- DUPLICATE ORDER INVESTIGATION ---")

# Find all rows with repeated order IDs
duplicate_orders = orders[
    orders.duplicated(subset="order_id", keep=False)
]

print("Rows with repeated order IDs:", len(duplicate_orders))

print("\nNumber of repeated order IDs:")
print(duplicate_orders["order_id"].nunique())

print("\nStatus of repeated order IDs:")
print(duplicate_orders["status"].value_counts())

print("\nSample repeated orders:")
print(
    duplicate_orders[
        ["order_id", "status", "gmv", "city"]
    ].head(15)
)
print("\n--- REPEATED ORDER ID DETAILS ---")

sample_id = duplicate_orders["order_id"].iloc[0]

print("Sample order ID:", sample_id)

print(
    orders[orders["order_id"] == sample_id][
        ["order_id", "status", "gmv", "discount",
         "created_at", "source_system"]
    ].to_string(index=False)
)
print("\n--- TIMESTAMP CONVERSION TO IST ---")

# Convert app timestamps (already in IST)
app_mask = orders["source_system"] == "app"

orders.loc[app_mask, "created_at"] = (
    pd.to_datetime(orders.loc[app_mask, "created_at"])
    .dt.tz_localize("Asia/Kolkata")
)

# Convert legacy POS timestamps (UTC) into IST
legacy_mask = orders["source_system"] == "legacy_pos"

orders.loc[legacy_mask, "created_at"] = (
    pd.to_datetime(orders.loc[legacy_mask, "created_at"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
)

# Display the sample order again
print(
    orders[orders["order_id"] == "O0043043"][
        ["order_id", "status", "created_at", "source_system"]
    ].to_string(index=False)
)
print("\n--- SAFE DUPLICATE CLEANING ---")

# Remove exact duplicate rows
orders_clean = orders.drop_duplicates().copy()

print("Rows before cleaning:", len(orders))
print("Rows after exact duplicate removal:", len(orders_clean))
print("Exact duplicate rows removed:", len(orders) - len(orders_clean))

# Check repeated order IDs
print("\nRepeated order IDs after exact duplicate removal:",
      orders_clean["order_id"].duplicated().sum())

# Check one order across both systems
print("\nSample order after timestamp conversion:")

print(
    orders_clean[orders_clean["order_id"] == "O0043043"][
        ["order_id", "status", "gmv", "created_at", "source_system"]
    ].to_string(index=False)
)
print("\n--- REMAINING DUPLICATE INVESTIGATION ---")

repeated_clean = orders_clean[
    orders_clean.duplicated(subset="order_id", keep=False)
]

print("Rows with repeated IDs:", len(repeated_clean))

print("\nRepeated ID status combinations:")
print(
    repeated_clean.groupby(["status", "source_system"]).size()
)

print("\nThree sample repeated order IDs:")

sample_ids = repeated_clean["order_id"].drop_duplicates().head(3)

for order in sample_ids:
    print("\nOrder ID:", order)

    print(
        repeated_clean[repeated_clean["order_id"] == order][
            ["order_id", "status", "gmv", "discount",
             "created_at", "source_system", "city"]
        ].to_string(index=False)
    )
    print("\n--- CITY STANDARDIZATION ---")

# Remove extra spaces and standardize capitalization
orders_clean["city"] = orders_clean["city"].str.strip().str.lower()

# Map different spellings to standard city names
city_mapping = {
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad"
}

orders_clean["city"] = orders_clean["city"].map(city_mapping)

print("\nStandardized city counts:")
print(orders_clean["city"].value_counts())

print("\n--- REMOVE DUPLICATE ORDER REPRESENTATIONS ---")

# Compare all columns except source_system
duplicate_columns = [
    col for col in orders_clean.columns
    if col != "source_system"
]

before = len(orders_clean)

orders_clean = orders_clean.drop_duplicates(
    subset=duplicate_columns
).copy()

print("Rows before:", before)
print("Rows after:", len(orders_clean))
print("Duplicate representations removed:", before - len(orders_clean))

print("\nRemaining repeated order IDs:",
      orders_clean["order_id"].duplicated().sum())
print("\n--- REMOVE TEST ORDERS ---")

before = len(orders_clean)

# Remove test orders
orders_clean = orders_clean[
    orders_clean["is_test"] == False
].copy()

print("Rows before removing test orders:", before)
print("Rows after removing test orders:", len(orders_clean))
print("Test orders removed:", before - len(orders_clean))

# Separate records by status
delivered_orders = orders_clean[
    orders_clean["status"] == "DELIVERED"
].copy()

refund_orders = orders_clean[
    orders_clean["status"] == "REFUNDED"
].copy()

cancelled_orders = orders_clean[
    orders_clean["status"] == "CANCELLED"
].copy()

print("\n--- FINAL STATUS COUNTS ---")
print("Delivered orders:", len(delivered_orders))
print("Refund records:", len(refund_orders))
print("Cancelled orders:", len(cancelled_orders))

print("\n--- NIGHT AND DAY ORDER ANALYSIS ---")

# Ensure timestamps are consistently stored in IST
orders_clean["created_at"] = (
    pd.to_datetime(orders_clean["created_at"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
)

# Keep delivered orders for the main analysis
delivered_orders = orders_clean[
    orders_clean["status"] == "DELIVERED"
].copy()

# Extract hour
delivered_orders["hour"] = delivered_orders["created_at"].dt.hour

# Classify night and day
delivered_orders["time_period"] = np.where(
    delivered_orders["hour"].between(0, 3),
    "Night",
    "Day"
)

# Display all-period counts
print("\nAll delivered orders:")
print(delivered_orders["time_period"].value_counts())

# Filter orders since launch
launch_orders = delivered_orders[
    delivered_orders["created_at"] >= "2026-09-28 00:00:00+05:30"
].copy()

print("\nDelivered orders since launch:")
print(launch_orders["time_period"].value_counts())

# Calculate night order share since launch
night_count = (launch_orders["time_period"] == "Night").sum()
total_count = len(launch_orders)

night_share = (night_count / total_count) * 100

print("\nNight orders:", night_count)
print("Total orders since launch:", total_count)
print("Night order share:", round(night_share, 2), "%")
print("\n--- NIGHT AND DAY ORDER ANALYSIS ---")

# Convert timestamps to IST
orders_clean["created_at"] = (
    pd.to_datetime(orders_clean["created_at"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
)

# Select delivered orders
delivered_orders = orders_clean[
    orders_clean["status"] == "DELIVERED"
].copy()

# Extract hour
delivered_orders["hour"] = delivered_orders["created_at"].dt.hour

# Classify night and day
delivered_orders["time_period"] = np.where(
    delivered_orders["hour"].between(0, 3),
    "Night",
    "Day"
)

print("\nAll delivered orders:")
print(delivered_orders["time_period"].value_counts())

# Filter orders since launch date
launch_orders = delivered_orders[
    delivered_orders["created_at"] >= "2026-09-28 00:00:00+05:30"
].copy()

print("\nDelivered orders since launch:")
print(launch_orders["time_period"].value_counts())

# Calculate night order share
night_count = (launch_orders["time_period"] == "Night").sum()
total_count = len(launch_orders)

night_share = (night_count / total_count) * 100

print("\nNight orders:", night_count)
print("Total orders since launch:", total_count)
print("Night order share:", round(night_share, 2), "%")