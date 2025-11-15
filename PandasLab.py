
import pandas as pd
from pathlib import Path
import json

INPUT = Path("sample.csv")
CLEANED_OUT = Path("sample_cleaned.csv")
SUMMARY_OUT = Path("sample_summary.json")

if not INPUT.exists():
    raise FileNotFoundError(f"Put your sample.csv in this folder. Expected: {INPUT.resolve()}")

# 1) Create DataFrames
# 1a: From CSV
df_csv = pd.read_csv(INPUT)
print("1a) DataFrame from CSV loaded — shape:", df_csv.shape)

# 1b: From Python lists/dicts (example new transactions)
new_rows = [
    {"transaction_id": "2001", "store_id": 1, "store_name": "Downtown", "date": "2025-10-06",
     "product_id": 507, "product_name": "Eraser", "quantity": 3, "unit_price": 0.50, "customer_id": "2010", "promo_code": ""},
    {"transaction_id": "2002", "store_id": 2, "store_name": "Suburb", "date": "2025-10-06",
     "product_id": 501, "product_name": "Notebook", "quantity": 1, "unit_price": 3.50, "customer_id": None, "promo_code": "DISC5"},
]
df_from_list = pd.DataFrame(new_rows)
print("1b) DataFrame from Python list-of-dicts — shape:", df_from_list.shape)

# Combine for demonstration (but don't overwrite input CSV)
df = pd.concat([df_csv, df_from_list], ignore_index=True, sort=False)
print("Combined DF shape (CSV + two example rows):", df.shape)
print()

# normalize column names and find key cols
df.columns = [c.strip() for c in df.columns]

# helpers to detect common column names
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

qty_col = find_col(df, ("quantity", "qty", "count"))
price_col = find_col(df, ("unit_price", "unitprice", "price"))
transaction_col = find_col(df, ("transaction_id", "transaction"))
product_col = find_col(df, ("product_name", "product_id"))
store_col = find_col(df, ("store_name", "store_id"))

# 4) Simple cleaning 
print("4) Cleaning steps starting...")

# 4a: Fill missing customer_id
if "customer_id" in df.columns:
    df["customer_id"] = df["customer_id"].fillna("UNKNOWN").astype(str).str.strip()
else:
    df["customer_id"] = "UNKNOWN"

# 4b: Normalize promo code
promo_col = find_col(df, ("promo_code", "promo", "coupon"))
if promo_col:
    df[promo_col] = df[promo_col].fillna("NONE").astype(str).str.strip()
    df = df.rename(columns={promo_col: "promo_code"})
else:
    df["promo_code"] = "NONE"

# 4c: Parse dates
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
else:
    raise KeyError("No 'date' column found — required.")

# 4d: Numeric coercion for quantity & price
if not qty_col:
    raise KeyError("No quantity column found")
if not price_col:
    raise KeyError("No price/unit_price column found")
df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0).astype(int)
df[price_col] = pd.to_numeric(df[price_col], errors="coerce").fillna(0.0).astype(float)

# 4e: Recompute total column to ensure consistency
df["total"] = df[qty_col] * df[price_col]

# 4f: Fill missing store_name from store_id if needed
if "store_name" not in df.columns and "store_id" in df.columns:
    df["store_name"] = df["store_id"].astype(str)

# 4g: Drop exact duplicates
before = len(df)
df = df.drop_duplicates()
dropped_dups = before - len(df)
print(f" - dropped exact duplicates: {dropped_dups}")

# Save cleaned CSV 
df.to_csv(CLEANED_OUT, index=False)
print(f" - cleaned CSV written to {CLEANED_OUT}")
print()

# 2) Filtering & subsetting examples
print("2) Filtering & subsetting examples")

# a) Sales for a store 
store_name_example = "Suburb"
sales_suburb = df[df["store_name"] == store_name_example]
print(f" - rows for store '{store_name_example}': {len(sales_suburb)}")

# b) Date-range filter
start, end = "2025-10-02", "2025-10-04"
mask = (df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))
date_range_df = df.loc[mask]
print(f" - rows between {start} and {end}: {len(date_range_df)}")

# c) High-value transactions (total > threshold)
threshold = 5.0
high_value = df[df["total"] > threshold]
print(f" - high-value transactions (total>{threshold}): {len(high_value)}")

# d) Subset columns example
subset_cols = [transaction_col or "transaction_id", "store_name", "date", "product_name" if "product_name" in df.columns else "product_id", "total"]
subset_df = df.loc[:, [c for c in subset_cols if c in df.columns]]
print(" - subset sample:")
print(subset_df.head(3).to_string(index=False))
print()

# 3) Descriptive stats & group summaries
print("3) Descriptive statistics & group summaries")

print(" - numeric summary (quantity, unit price, total):")
print(df[[qty_col, price_col, "total"]].describe(), "\n")

# totals by store (store_name)
totals_by_store = df.groupby("store_name", as_index=False)["total"].sum().rename(columns={"total": "store_total"})
avg_basket = df.groupby("store_name", as_index=False)["total"].mean().rename(columns={"total": "avg_basket"})
store_summary = totals_by_store.merge(avg_basket, on="store_name")
print(" - store summary (totals & avg basket):")
print(store_summary.to_string(index=False))
print()

# Top products by quantity
prod_key = "product_name" if "product_name" in df.columns else "product_id"
top_products = df.groupby(prod_key, as_index=False)[qty_col].sum().sort_values(qty_col, ascending=False)
print(" - top products by quantity (top 5):")
print(top_products.head(5).to_string(index=False))
print()

# 5) Mini ETL pipeline:
print("5) Running mini ETL (transform + write JSON)")

def transform_for_summary(df_in):
    # aggregate per store_name per date
    agg = (
        df_in.groupby(["store_name", "date"], as_index=False)
             .agg(transactions=(transaction_col or "transaction_id", "count"),
                  total_sales=("total", "sum"),
                  avg_sale=("total", "mean"))
             .sort_values(["store_name", "date"])
    )
    # convert dates to ISO strings for JSON
    agg["date"] = agg["date"].dt.strftime("%Y-%m-%d")
    return agg

agg_df = transform_for_summary(df)
# write JSON
agg_df.to_json(SUMMARY_OUT, orient="records", date_format="iso")
print(f" - summary JSON written to {SUMMARY_OUT}")
print()

# 6) Short hands-on test (auto-compute answers) & assignment hint
print("6) Hands-on test answers (auto-computed):")

# Q1: How many transactions and total sales does store 'Suburb' have?
q1_store = "Suburb"
q1_df = df[df["store_name"] == q1_store]
q1_count = len(q1_df)
q1_total = q1_df["total"].sum()
print(f" Q1: {q1_store} — transactions: {q1_count}, total_sales: {q1_total:.2f}")

# Q2: Identify duplicate transactions and how many dropped 
if transaction_col and transaction_col in df_csv.columns:
    # count duplicates by transaction_id in original file
    orig = pd.read_csv(INPUT)
    dup_count = orig.duplicated(subset=[transaction_col], keep="first").sum()
else:
    dup_count = "N/A (no transaction_id column)"
print(f" Q2: duplicate transaction rows in original file : {dup_count}")

# Q3: Top-3 products by total quantity sold
top3 = top_products.head(3)
print(" Q3: Top-3 products by quantity sold:")
print(top3.to_string(index=False))

# Q4: For transactions between 2025-10-02 and 2025-10-04, average basket (mean total)
mask_q4 = (df["date"] >= pd.to_datetime("2025-10-02")) & (df["date"] <= pd.to_datetime("2025-10-04"))
if df.loc[mask_q4, "total"].empty:
    print(" Q4: No transactions in date range 2025-10-02 to 2025-10-04")
else:
    print(f" Q4: Avg basket (2025-10-02 to 2025-10-04): {df.loc[mask_q4, 'total'].mean():.2f}")

# Q5: Save cleaned dataset and show first 5 rows
print("\n Q5: First 5 rows of cleaned data:")
print(df.head(5).to_string(index=False))

print()

print("Done - files written:", CLEANED_OUT.name, ",", SUMMARY_OUT.name)
