import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Sales & Inventory Forecasting",
    page_icon="📊",
    layout="wide"
)


# =========================
# Login
# =========================

USERNAME = "admin"
PASSWORD = "12345"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# =========================
# CSS
# =========================

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1a237e, #3949ab);
        padding: 35px;
        border-radius: 22px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.18);
    }

    .hero-title {
        font-size: 40px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        font-size: 18px;
    }

    .metric-box {
        background-color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0px 3px 10px rgba(0,0,0,0.10);
        margin-bottom: 10px;
    }

    .metric-title {
        font-size: 15px;
        color: #555;
    }

    .metric-value {
        font-size: 26px;
        color: #1a237e;
        font-weight: 800;
    }

    .card {
        background-color: white;
        padding: 22px;
        border-radius: 18px;
        box-shadow: 0px 3px 12px rgba(0,0,0,0.08);
        border-left: 6px solid #3949ab;
        margin-bottom: 18px;
    }

    .alert-card {
        background-color: #fff3e0;
        padding: 18px;
        border-radius: 15px;
        border-left: 6px solid #ef6c00;
        margin-top: 15px;
    }

    .success-card {
        background-color: #e8f5e9;
        padding: 18px;
        border-radius: 15px;
        border-left: 6px solid #2e7d32;
        margin-top: 15px;
    }

    .footer {
        text-align: center;
        padding: 20px;
        color: #555;
        font-size: 14px;
        margin-top: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


if not st.session_state.logged_in:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">📊 Sales & Inventory Forecasting</div>
            <div class="hero-subtitle">Login to access the demand forecasting dashboard</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns([1, 1.2, 1])

    with c2:
        st.subheader("Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
            if username == USERNAME and password == PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password")

        st.info("Demo Login: admin / 12345")

    st.stop()


# =========================
# Helper Functions
# =========================

def validate_data(df):
    required_columns = ["Date", "Product", "Category", "Quantity", "Price", "Stock"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        return False, missing_columns

    return True, []


def prepare_data(df):
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Stock"] = pd.to_numeric(df["Stock"], errors="coerce")

    df = df.dropna(subset=["Date", "Product", "Category", "Quantity", "Price", "Stock"])

    df["Revenue"] = df["Quantity"] * df["Price"]
    df["Month"] = df["Date"].dt.to_period("M").astype(str)

    return df


def forecast_next_month(product_df):
    monthly = product_df.groupby("Month")["Quantity"].sum().reset_index()
    monthly = monthly.sort_values("Month")

    if len(monthly) < 2:
        return None, monthly

    monthly["Month_Index"] = np.arange(len(monthly))

    X = monthly[["Month_Index"]]
    y = monthly["Quantity"]

    model = LinearRegression()
    model.fit(X, y)

    next_month_index = np.array([[len(monthly)]])
    forecast_qty = model.predict(next_month_index)[0]
    forecast_qty = max(round(forecast_qty, 2), 0)

    return forecast_qty, monthly


def create_forecast_report(df):
    products = df["Product"].unique()
    report_data = []

    for product in products:
        product_df = df[df["Product"] == product]
        forecast_qty, monthly = forecast_next_month(product_df)

        if forecast_qty is None:
            forecast_qty = 0

        current_stock = product_df.sort_values("Date")["Stock"].iloc[-1]
        total_sold = product_df["Quantity"].sum()
        revenue = product_df["Revenue"].sum()

        reorder_qty = max(round(forecast_qty - current_stock, 2), 0)

        if current_stock < forecast_qty:
            risk = "High Shortage Risk"
        elif current_stock < forecast_qty * 1.5:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        if reorder_qty > 0:
            recommendation = f"Reorder {reorder_qty} units"
        else:
            recommendation = "Stock sufficient"

        report_data.append({
            "Product": product,
            "Total Sold": total_sold,
            "Revenue": revenue,
            "Current Stock": current_stock,
            "Next Month Forecast": forecast_qty,
            "Suggested Reorder Qty": reorder_qty,
            "Stock Risk": risk,
            "Recommendation": recommendation
        })

    return pd.DataFrame(report_data)


def convert_df_to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def plot_monthly_sales(monthly_sales):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(monthly_sales["Month"], monthly_sales["Revenue"], marker="o")
    ax.set_title("Monthly Revenue Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True)
    st.pyplot(fig)


def plot_top_products(top_products):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(top_products["Product"], top_products["Revenue"])
    ax.set_title("Top Products by Revenue")
    ax.set_xlabel("Product")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)


def plot_category_sales(category_sales):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.pie(
        category_sales["Revenue"],
        labels=category_sales["Category"],
        autopct="%1.1f%%",
        startangle=90
    )
    ax.set_title("Category-wise Revenue Share")
    st.pyplot(fig)


def plot_product_forecast(df, product):
    product_df = df[df["Product"] == product]
    forecast_qty, monthly = forecast_next_month(product_df)

    if forecast_qty is None:
        st.warning("Need at least 2 months of data to forecast this product.")
        return

    next_month_label = "Next Month"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(monthly["Month"], monthly["Quantity"], marker="o", label="Historical Sales")
    ax.scatter(next_month_label, forecast_qty, s=120, label="Forecast")
    ax.set_title(f"Demand Forecast for {product}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Quantity Sold")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

    st.success(f"Forecasted demand for next month: {forecast_qty} units")


def generate_business_insights(df, forecast_report):
    insights = []

    top_revenue_row = forecast_report.sort_values("Revenue", ascending=False).head(1)
    if not top_revenue_row.empty:
        product = top_revenue_row.iloc[0]["Product"]
        revenue = top_revenue_row.iloc[0]["Revenue"]
        insights.append(f"{product} is the highest revenue product with revenue of ₹{revenue:,.0f}.")

    top_qty_row = forecast_report.sort_values("Total Sold", ascending=False).head(1)
    if not top_qty_row.empty:
        product = top_qty_row.iloc[0]["Product"]
        qty = top_qty_row.iloc[0]["Total Sold"]
        insights.append(f"{product} is the fastest-moving product with {qty:,.0f} units sold.")

    high_risk = forecast_report[forecast_report["Stock Risk"] == "High Shortage Risk"]
    if not high_risk.empty:
        risk_products = ", ".join(high_risk["Product"].head(5).tolist())
        insights.append(f"High shortage risk found for: {risk_products}. Immediate reorder is recommended.")
    else:
        insights.append("No high stock shortage risk found based on current forecast.")

    slow_row = forecast_report.sort_values("Total Sold", ascending=True).head(1)
    if not slow_row.empty:
        product = slow_row.iloc[0]["Product"]
        insights.append(f"{product} is the slowest-moving product. Review stock holding and promotion strategy.")

    monthly_revenue = df.groupby("Month")["Revenue"].sum().reset_index()
    if len(monthly_revenue) >= 2:
        first_revenue = monthly_revenue.iloc[0]["Revenue"]
        last_revenue = monthly_revenue.iloc[-1]["Revenue"]

        if last_revenue > first_revenue:
            insights.append("Overall revenue trend is increasing compared with the first month.")
        elif last_revenue < first_revenue:
            insights.append("Overall revenue trend is decreasing compared with the first month.")
        else:
            insights.append("Overall revenue trend is stable.")

    return insights


def create_pdf_report(total_revenue, total_quantity, total_products, forecast_report, insights):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4
    y = height - 50

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, y, "Sales & Inventory Forecasting Report")

    y -= 30
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    y -= 40
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Business Summary")

    y -= 22
    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, y, f"Total Revenue: Rs. {total_revenue:,.0f}")
    y -= 18
    pdf.drawString(50, y, f"Total Quantity Sold: {total_quantity:,.0f}")
    y -= 18
    pdf.drawString(50, y, f"Total Products: {total_products}")

    y -= 35
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Business Insights")

    y -= 20
    pdf.setFont("Helvetica", 10)
    for insight in insights:
        pdf.drawString(60, y, f"- {insight[:90]}")
        y -= 15
        if y < 80:
            pdf.showPage()
            y = height - 50

    y -= 25
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Forecast Summary")

    y -= 20
    pdf.setFont("Helvetica", 9)

    for _, row in forecast_report.head(10).iterrows():
        line = (
            f"{row['Product']} | Forecast: {row['Next Month Forecast']} | "
            f"Stock: {row['Current Stock']} | Reorder: {row['Suggested Reorder Qty']} | "
            f"Risk: {row['Stock Risk']}"
        )
        pdf.drawString(50, y, line[:110])
        y -= 14

        if y < 80:
            pdf.showPage()
            y = height - 50

    pdf.save()
    buffer.seek(0)

    return buffer


# =========================
# Sidebar
# =========================

with st.sidebar:
    st.title("📊 Forecast AI")
    st.success("Logged in")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.markdown("---")
    st.subheader("Required CSV Columns")
    st.write("Date")
    st.write("Product")
    st.write("Category")
    st.write("Quantity")
    st.write("Price")
    st.write("Stock")

    st.markdown("---")
    st.subheader("Project Skills")
    st.write("Python")
    st.write("Pandas")
    st.write("Matplotlib")
    st.write("Scikit-learn")
    st.write("Linear Regression")
    st.write("Streamlit")


# =========================
# Hero
# =========================

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📊 Smart Sales & Inventory Demand Forecasting</div>
        <div class="hero-subtitle">
            Analyze sales trends, forecast demand, calculate reorder quantity, and identify stock shortage risks
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# File Upload
# =========================

st.markdown(
    """
    <div class="card">
        <h3>Upload Sales CSV File</h3>
        <p>
        Upload a CSV file with Date, Product, Category, Quantity, Price, and Stock columns.
        The dashboard will analyze sales performance and forecast next month demand.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
use_sample = st.checkbox("Use sample sales data")

df = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_sample:
    try:
        df = pd.read_csv("sample_sales_data.csv")
    except FileNotFoundError:
        st.error("sample_sales_data.csv not found. Please create the sample file first.")


# =========================
# Main Dashboard
# =========================

if df is not None:
    is_valid, missing_columns = validate_data(df)

    if not is_valid:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        st.stop()

    df = prepare_data(df)

    if df.empty:
        st.error("No valid data found after cleaning.")
        st.stop()

    st.success("Data loaded successfully.")

    # Filters
    st.markdown("## Filters")

    date_min = df["Date"].min()
    date_max = df["Date"].max()

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        start_date = st.date_input("Start Date", date_min)

    with f2:
        end_date = st.date_input("End Date", date_max)

    with f3:
        selected_category = st.multiselect(
            "Select Category",
            options=sorted(df["Category"].unique()),
            default=sorted(df["Category"].unique())
        )

    with f4:
        selected_product = st.multiselect(
            "Select Product",
            options=sorted(df["Product"].unique()),
            default=sorted(df["Product"].unique())
        )

    filtered_df = df[
        (df["Date"] >= pd.to_datetime(start_date)) &
        (df["Date"] <= pd.to_datetime(end_date)) &
        (df["Category"].isin(selected_category)) &
        (df["Product"].isin(selected_product))
    ]

    if filtered_df.empty:
        st.warning("No data available for selected filters.")
        st.stop()

    total_revenue = filtered_df["Revenue"].sum()
    total_quantity = filtered_df["Quantity"].sum()
    total_products = filtered_df["Product"].nunique()
    average_order_value = total_revenue / len(filtered_df)

    # Metrics
    st.markdown("## Business Summary")

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-title">Total Revenue</div>
                <div class="metric-value">₹{total_revenue:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-title">Quantity Sold</div>
                <div class="metric-value">{total_quantity:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-title">Products</div>
                <div class="metric-value">{total_products}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m4:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-title">Avg Order Value</div>
                <div class="metric-value">₹{average_order_value:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with st.expander("View Cleaned Data"):
        st.dataframe(filtered_df, use_container_width=True)

    # Aggregations
    monthly_sales = filtered_df.groupby("Month")["Revenue"].sum().reset_index()

    product_sales = filtered_df.groupby("Product").agg({
        "Quantity": "sum",
        "Revenue": "sum",
        "Stock": "last"
    }).reset_index()

    top_products = product_sales.sort_values("Revenue", ascending=False).head(5)
    slow_products = product_sales.sort_values("Quantity", ascending=True).head(5)
    category_sales = filtered_df.groupby("Category")["Revenue"].sum().reset_index()

    # Charts
    st.markdown("## Visual Analytics")

    c1, c2 = st.columns(2)

    with c1:
        plot_monthly_sales(monthly_sales)

    with c2:
        plot_top_products(top_products)

    st.markdown("## Category-wise Revenue")
    plot_category_sales(category_sales)

    # Product Performance
    st.markdown("## Product Performance")

    p1, p2 = st.columns(2)

    with p1:
        st.subheader("Top Products")
        st.dataframe(top_products, use_container_width=True)

    with p2:
        st.subheader("Slow-Moving Products")
        st.dataframe(slow_products, use_container_width=True)

    # Forecast Report
    st.markdown("## Demand Forecast & Reorder Recommendation")

    forecast_report = create_forecast_report(filtered_df)

    st.dataframe(forecast_report, use_container_width=True)

    high_risk_items = forecast_report[forecast_report["Stock Risk"] == "High Shortage Risk"]

    if not high_risk_items.empty:
        st.markdown(
            """
            <div class="alert-card">
                <h3>Stock Shortage Alert</h3>
                <p>Some products have high shortage risk. Immediate reorder is recommended.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.dataframe(high_risk_items, use_container_width=True)
    else:
        st.markdown(
            """
            <div class="success-card">
                <h3>No High Shortage Risk</h3>
                <p>Current stock is sufficient based on next month forecast.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Product-wise forecast chart
    st.markdown("## Product-wise Forecast Chart")

    selected_forecast_product = st.selectbox(
        "Select product for forecast chart",
        options=sorted(filtered_df["Product"].unique())
    )

    plot_product_forecast(filtered_df, selected_forecast_product)

    # Business Insights
    st.markdown("## Automated Business Insights")

    insights = generate_business_insights(filtered_df, forecast_report)

    for insight in insights:
        st.write("✅", insight)

    # Downloads
    st.markdown("## Download Reports")

    report_csv = convert_df_to_csv(forecast_report)
    filtered_csv = convert_df_to_csv(filtered_df)
    pdf_report = create_pdf_report(
        total_revenue,
        total_quantity,
        total_products,
        forecast_report,
        insights
    )

    d1, d2, d3 = st.columns(3)

    with d1:
        st.download_button(
            label="Download Forecast CSV",
            data=report_csv,
            file_name="forecast_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d2:
        st.download_button(
            label="Download Filtered Data CSV",
            data=filtered_csv,
            file_name="filtered_sales_data.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d3:
        st.download_button(
            label="Download PDF Report",
            data=pdf_report,
            file_name="sales_forecast_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

else:
    st.info("Upload a CSV file or select 'Use sample sales data' to start.")


# =========================
# About
# =========================

st.markdown("---")
st.markdown("## About This Project")

st.markdown(
    """
    This project analyzes sales and inventory data using Python and Streamlit.
    It calculates revenue, quantity sold, top products, slow-moving products,
    monthly sales trends, and next month demand forecast.

    Demand forecasting is performed using Linear Regression on historical monthly sales quantity.
    The system compares forecasted demand with current stock and suggests reorder quantity.

    This project demonstrates:

    - Data cleaning
    - Sales analytics
    - Demand forecasting
    - Inventory risk analysis
    - Reorder quantity calculation
    - Business insights generation
    - PDF and CSV report download
    - Streamlit dashboard development
    """
)

st.markdown(
    """
    <div class="footer">
        Developed as a Data Analytics Portfolio Project | Sales & Inventory Forecasting Dashboard
    </div>
    """,
    unsafe_allow_html=True
)