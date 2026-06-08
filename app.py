# Advanced Sales Forecasting Streamlit Dashboard


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

# ------------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
        color: white;
    }

    .stMetric {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 10px;
    }

    h1, h2, h3 {
        color: #4CAF50;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------
# TITLE
# ------------------------------------------------------

st.title("📈 Sales & Demand Forecasting Dashboard")

st.write(
    """
    This dashboard predicts future sales using historical
    Superstore business data and Machine Learning.
    """
)

# ------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------

@st.cache_data

def load_data():
    df = pd.read_csv(
        "data/Sample - Superstore.csv",
        encoding="latin1"
    )

    df["Order Date"] = pd.to_datetime(df["Order Date"])

    return df


df = load_data()

# ------------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------------

st.sidebar.header("📊 Dashboard Filters")

regions = st.sidebar.multiselect(
    "Select Region",
    options=df["Region"].unique(),
    default=df["Region"].unique()
)

categories = st.sidebar.multiselect(
    "Select Category",
    options=df["Category"].unique(),
    default=df["Category"].unique()
)

# ------------------------------------------------------
# FILTER DATA
# ------------------------------------------------------

filtered_df = df[
    (df["Region"].isin(regions)) &
    (df["Category"].isin(categories))
]

# ------------------------------------------------------
# KPI METRICS
# ------------------------------------------------------

st.subheader("📌 Business KPIs")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sales",
        f"${filtered_df['Sales'].sum():,.0f}"
    )

with col2:
    st.metric(
        "Total Profit",
        f"${filtered_df['Profit'].sum():,.0f}"
    )

with col3:
    st.metric(
        "Total Orders",
        f"{filtered_df.shape[0]:,}"
    )

with col4:
    st.metric(
        "Average Sales",
        f"${filtered_df['Sales'].mean():,.2f}"
    )

# ------------------------------------------------------
# MONTHLY SALES
# ------------------------------------------------------

monthly_sales = filtered_df.groupby(
    filtered_df["Order Date"].dt.to_period("M")
)["Sales"].sum()

monthly_sales = monthly_sales.reset_index()

monthly_sales["Order Date"] = (
    monthly_sales["Order Date"]
    .dt.to_timestamp()
)

# ------------------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------------------

monthly_sales["Month"] = (
    monthly_sales["Order Date"].dt.month
)

monthly_sales["Year"] = (
    monthly_sales["Order Date"].dt.year
)

monthly_sales["Time_Index"] = np.arange(
    len(monthly_sales)
)

# ------------------------------------------------------
# TRAIN MODEL
# ------------------------------------------------------

X = monthly_sales[
    ["Month", "Year", "Time_Index"]
]

y = monthly_sales["Sales"]

model = LinearRegression()

model.fit(X, y)

predictions = model.predict(X)

# ------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------

mae = mean_absolute_error(y, predictions)

rmse = np.sqrt(
    mean_squared_error(y, predictions)
)

r2 = r2_score(y, predictions)

st.subheader("🤖 Model Performance")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("MAE", f"{mae:,.2f}")

with m2:
    st.metric("RMSE", f"{rmse:,.2f}")

with m3:
    st.metric("R² Score", f"{r2:.2f}")

# ------------------------------------------------------
# SALES TREND CHART
# ------------------------------------------------------

st.subheader("📈 Historical Sales Trend")

fig1, ax1 = plt.subplots(figsize=(14,6))

ax1.plot(
    monthly_sales["Order Date"],
    monthly_sales["Sales"],
    marker="o"
)

ax1.set_xlabel("Date")
ax1.set_ylabel("Sales")
ax1.set_title("Monthly Sales Trend")
ax1.grid(True)

st.pyplot(fig1)

# ------------------------------------------------------
# MOVING AVERAGE
# ------------------------------------------------------

monthly_sales["Moving_Average"] = (
    monthly_sales["Sales"]
    .rolling(window=3)
    .mean()
)

st.subheader("📉 Sales vs Moving Average")

fig2, ax2 = plt.subplots(figsize=(14,6))

ax2.plot(
    monthly_sales["Order Date"],
    monthly_sales["Sales"],
    label="Sales"
)

ax2.plot(
    monthly_sales["Order Date"],
    monthly_sales["Moving_Average"],
    label="3-Month Moving Average"
)

ax2.legend()
ax2.grid(True)

st.pyplot(fig2)

# ------------------------------------------------------
# FUTURE FORECAST
# ------------------------------------------------------

st.subheader("🔮 Future Sales Forecast")

future_months = st.slider(
    "Forecast Future Months",
    1,
    24,
    6
)

last_date = monthly_sales["Order Date"].max()

future_dates = pd.date_range(
    last_date + pd.offsets.MonthBegin(),
    periods=future_months,
    freq="MS"
)

future_df = pd.DataFrame({
    "Order Date": future_dates
})

future_df["Month"] = (
    future_df["Order Date"].dt.month
)

future_df["Year"] = (
    future_df["Order Date"].dt.year
)

future_df["Time_Index"] = np.arange(
    len(monthly_sales),
    len(monthly_sales) + future_months
)

future_predictions = model.predict(
    future_df[
        ["Month", "Year", "Time_Index"]
    ]
)

future_df["Forecast Sales"] = (
    future_predictions
)

# ------------------------------------------------------
# FORECAST CHART
# ------------------------------------------------------

fig3, ax3 = plt.subplots(figsize=(14,6))

ax3.plot(
    monthly_sales["Order Date"],
    monthly_sales["Sales"],
    label="Historical Sales"
)

ax3.plot(
    future_df["Order Date"],
    future_df["Forecast Sales"],
    linestyle="--",
    marker="o",
    label="Forecast Sales"
)

ax3.set_title("Sales Forecast")
ax3.set_xlabel("Date")
ax3.set_ylabel("Sales")
ax3.legend()
ax3.grid(True)

st.pyplot(fig3)

# ------------------------------------------------------
# FORECAST TABLE
# ------------------------------------------------------

st.subheader("📋 Forecast Table")

st.dataframe(
    future_df[
        ["Order Date", "Forecast Sales"]
    ]
)

# ------------------------------------------------------
# DOWNLOAD CSV
# ------------------------------------------------------

csv = future_df.to_csv(index=False)

st.download_button(
    label="⬇ Download Forecast CSV",
    data=csv,
    file_name="sales_forecast.csv",
    mime="text/csv"
)

# ------------------------------------------------------
# BUSINESS INSIGHTS
# ------------------------------------------------------

st.subheader("💡 Business Insights")

st.write(
    """
    ### Key Insights

    - Sales forecasting helps businesses manage inventory.
    - Historical trends show demand fluctuations.
    - Forecasting improves budgeting and staffing.
    - Businesses can reduce overstocking risks.
    - Region and category analysis improve decision-making.
    """
)

# ------------------------------------------------------
# RAW DATA
# ------------------------------------------------------

with st.expander("View Raw Dataset"):
    st.dataframe(filtered_df)


