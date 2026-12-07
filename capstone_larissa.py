"""
ISM2411 Capstone — Marketing Campaign Results Analysis
Author: Larissa Paiva
Date: December 6, 2026

Business Questions:
1. Which advertising channel generates the highest return on ad spend?
2. Which campaign type has the lowest cost per conversion?
3. Which months generate the most advertising revenue?

AI Disclosure: ChatGPT was used to assist with writing,
understanding, debugging, and interpreting Python code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create the charts folder if it does not already exist.
Path("charts").mkdir(exist_ok=True)

# ── 1. LOAD ──────────────────────────────────

DATA_FILE = "data/capstone_marketing.csv"
df = pd.read_csv(DATA_FILE)

print("RAW SHAPE:")
print(df.shape)

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nDATA INFORMATION:")
df.info()

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDESCRIPTIVE STATISTICS:")
print(df.describe())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nCHANNEL CATEGORIES:")
print(df["Channel"].value_counts())

# DATA CLEANING PLAN
# The original dataset contains 5,000 rows and 9 columns.
# Column names contain spaces and capital letters.
# There are 18 missing dates.
# There are 133 missing regions.
# There are 89 missing conversion values.
# There are 40 duplicate rows.
# Spend and revenue are stored as text instead of numbers.
# Some dates have incorrect formats or invalid values.
# Channel names have inconsistent capitalization and spaces.
# Paid Serch and Socail Media are spelling errors.
# Negative revenue values may represent refunds or adjustments.
# Conversion values of 9999 are unrealistic placeholders.


# ── 2. CLEAN ──────────────────────────────────

# Standardize column names to make them easier to use.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate records to avoid counting campaigns twice.
df = df.drop_duplicates()

# Convert dates and remove invalid or missing dates
# because they cannot be used in monthly analysis.
df["date"] = pd.to_datetime(
    df["date"], format="mixed", errors="coerce"
)

df = df.dropna(subset=["date"])

# Remove dollar signs and commas so money can be calculated.
for column in ["spend", "revenue"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False)
    df[column] = df[column].astype(float)

# Keep negative revenue to avoid overstating net revenue.
# These values may represent refunds or adjustments.

# Label missing regions as Unknown to preserve campaign data.
df["region"] = df["region"].fillna("Unknown")

# Remove unrealistic conversion values because they
# could make campaign performance appear better than it is.
df = df[df["conversions"] != 9999]

# Remove missing conversions rather than invent customer actions.
df = df.dropna(subset=["conversions"])

# Correct capitalization and extra spaces in channel names.
df["channel"] = df["channel"].str.strip().str.title()

# Correct spelling errors so each channel is grouped correctly.
df["channel"] = df["channel"].replace({
    "Paid Serch": "Paid Search",
    "Socail Media": "Social Media"
})

print("\nCLEAN SHAPE:")
print(df.shape)

print("\nREMAINING MISSING VALUES:")
print(df.isnull().sum())

print("\nCLEAN CHANNEL CATEGORIES:")
print(df["channel"].value_counts())

print("\nCLEAN DESCRIPTIVE STATISTICS:")
print(df.describe())

print("\nREMAINING DUPLICATES:")
print(df.duplicated().sum())


# ── 3. DERIVED COLUMNS ─────────────────────────

# Extract the month and quarter to analyze trends over time.
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter

# Calculate return on advertising spend.
df["roas"] = df["revenue"] / df["spend"]

# Calculate the percentage of impressions that became clicks.
df["click_through_rate"] = (
    df["clicks"] / df["impressions"]
) * 100

# Calculate the percentage of clicks that became conversions.
df["conversion_rate"] = (
    df["conversions"] / df["clicks"]
) * 100


# ── 4. DESCRIPTIVE SUMMARY ─────────────────────

print("\nDESCRIPTIVE STATISTICS (CLEAN):")
print(df.describe())

print("\nTOTAL ADVERTISING SPEND:")
print(round(df["spend"].sum(), 2))

print("\nTOTAL REVENUE:")
print(round(df["revenue"].sum(), 2))

print("\nTOTAL CONVERSIONS:")
print(df["conversions"].sum())

print("\nREVENUE BY CHANNEL:")
print(df.groupby("channel")["revenue"].sum().sort_values(
    ascending=False
))

print("\nFINAL CHANNEL CATEGORIES:")
print(df["channel"].value_counts())

print("\nFINAL MISSING VALUES:")
print(df.isnull().sum())


# ── 5. BUSINESS QUESTION 1 ─────────────────────

# Which advertising channel generates the highest
# return on ad spend?

channel_performance = df.groupby("channel")[
    ["revenue", "spend"]
].sum().reset_index()

# Divide total revenue by total spend for each channel.
channel_performance["roas"] = (
    channel_performance["revenue"] /
    channel_performance["spend"]
)

channel_performance = channel_performance.sort_values(
    "roas", ascending=False
)

print("\nQUESTION 1: RETURN ON AD SPEND BY CHANNEL")
print(channel_performance.round(2))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=channel_performance,
    x="channel",
    y="roas",
    color="steelblue"
)

plt.title("Return on Advertising Spend by Channel")
plt.xlabel("Advertising Channel")
plt.ylabel("Revenue per Dollar Spent ($)")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig(
    "charts/channel_roas.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Finding: Email generated $10.05 in revenue for every
# dollar spent, compared to only $0.53 for television.
# The company should consider testing a shift in some
# of its television advertising budget toward email marketing.


# ── 6. BUSINESS QUESTION 2 ─────────────────────

# Which campaign type has the lowest cost per conversion?

campaign_performance = df.groupby("campaign_type")[
    ["spend", "conversions"]
].sum().reset_index()

# Divide total spend by total conversions for each campaign type.
campaign_performance["cost_per_conversion"] = (
    campaign_performance["spend"] /
    campaign_performance["conversions"]
)

campaign_performance = campaign_performance.sort_values(
    "cost_per_conversion"
)

print("\nQUESTION 2: COST PER CONVERSION")
print(campaign_performance.round(2))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=campaign_performance,
    x="cost_per_conversion",
    y="campaign_type",
    color="seagreen"
)

plt.title("Cost per Conversion by Campaign Type")
plt.xlabel("Cost per Conversion ($)")
plt.ylabel("Campaign Type")

plt.tight_layout()
plt.savefig(
    "charts/campaign_cost.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Finding: Retargeting had the lowest cost per conversion
# at $37.88, compared to $141.31 for awareness campaigns.
# Retargeting costs approximately 73% less per conversion.
# The company should prioritize retargeting when its
# main goal is generating conversions at a lower cost.


# ── 7. BUSINESS QUESTION 3 ─────────────────────

# Which months generate the most advertising revenue?

monthly_revenue = df.groupby("month")[
    "revenue"
].sum().reset_index()

average_monthly_revenue = monthly_revenue["revenue"].mean()

print("\nQUESTION 3: MONTHLY REVENUE")
print(monthly_revenue.round(2))

print("\nAVERAGE MONTHLY REVENUE:")
print(round(average_monthly_revenue, 2))

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=monthly_revenue,
    x="month",
    y="revenue",
    marker="o",
    color="purple"
)

# Add an average line to compare monthly performance.
plt.axhline(
    average_monthly_revenue,
    color="gray",
    linestyle="--",
    label="Monthly Average"
)

plt.title("Monthly Advertising Revenue in 2025")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")

plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.ticklabel_format(style="plain", axis="y")
plt.legend()
plt.tight_layout()

plt.savefig(
    "charts/monthly_revenue.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Finding: November generated the highest revenue at
# $4,957,749.94, followed by December at $4,933,060.70.
# February had the lowest revenue at $1,812,164.01.
# The company should prepare its marketing campaigns
# before the holiday season and investigate whether
# additional advertising spending during this period is efficient.


# ── 8. SAVE CLEAN DATA ─────────────────────────

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")
print("All three charts saved to the charts folder.")
print("Final dataset shape:", df.shape)