
import streamlit as st
import pandas as pd
import numpy as np
import shap
import json
import matplotlib.pyplot as plt

from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="FINPULSE AI",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# PREMIUM MIDNIGHT EMERALD THEME
# -----------------------------------

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: #101820;
    color: #F4F0E8;
}

/* CONTENT AREA */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* TOP HEADER */
[data-testid="stHeader"] {
    background: #101820;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #0B1218;
    border-right: 1px solid #30433D;
}

[data-testid="stSidebar"] * {
    color: #E5E7EB;
}

/* HEADINGS */
h1, h2, h3 {
    color: #F4F0E8 !important;
    font-weight: 700 !important;
}

/* GENERAL TEXT */
p, label, .stMarkdown {
    color: #C5CEC9;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: #1B2A2A;
    border: 1px solid #345047;
    padding: 20px;
    border-radius: 14px;
}

/* METRIC VALUES */
[data-testid="stMetricValue"] {
    color: #42D6A4 !important;
}

/* BUTTONS */
.stButton > button,
.stFormSubmitButton > button {
    background: #42D6A4;
    color: #101820;
    border: 1px solid #42D6A4;
    border-radius: 9px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #D8B979;
    color: #101820;
    border-color: #D8B979;
}

/* INPUTS */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #1B2A2A;
    color: #F4F0E8;
    border: 1px solid #456056;
    border-radius: 8px;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: #1B2A2A;
    border: 1px dashed #42D6A4;
    border-radius: 12px;
    padding: 14px;
}

/* PLATFORM MODULE CARDS */
div[data-testid="stAlert"] {
    background: #1B2A2A !important;
    border: 1px solid #345047 !important;
    border-radius: 14px !important;
    color: #F4F0E8 !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #F4F0E8 !important;
}

/* WARNING BOX */
div[data-testid="stAlert"][kind="warning"] {
    background: #26352F !important;
    border: 1px solid #D8B979 !important;
}

/* TABS */
.stTabs [data-baseweb="tab"] {
    color: #C5CEC9;
}

.stTabs [aria-selected="true"] {
    color: #42D6A4 !important;
    border-bottom-color: #42D6A4 !important;
}

/* DIVIDERS */
hr {
    border-color: #345047;
}

/* LINKS */
a {
    color: #42D6A4 !important;
}

/* PROGRESS BAR */
.stProgress > div > div > div > div {
    background-color: #42D6A4;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #345047;
    border-radius: 10px;
}

/* FOOTER */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

# -----------------------------------
# LOAD SAVED MODELS AND DATA
# -----------------------------------

@st.cache_resource
def load_model():

    from xgboost import XGBClassifier

    model = XGBClassifier()

    model.load_model(
        str(BASE_DIR / "xgb_final_model.json")
    )

    with open(BASE_DIR / "threshold.json") as f:
        threshold = json.load(f)["threshold"]

    with open(BASE_DIR / "feature_names.json") as f:
        feature_names = json.load(f)

    return model, threshold, feature_names


@st.cache_data
def load_reference():
    return pd.read_csv(
        BASE_DIR / "health_reference.csv"
    )


model, threshold, feature_names = load_model()
reference = load_reference()

# -----------------------------------
# FINANCIAL HEALTH FEATURES
# -----------------------------------

health_features = {
    "Liquidity": [
        "Current Ratio",
        "Quick Ratio",
        "Cash/Current Liability",
        "Cash Flow to Liability"
    ],

    "Profitability": [
        "Net Income to Total Assets",
        "Persistent EPS in the Last Four Seasons",
        "Operating Profit Rate",
        "Net profit before tax/Paid-in capital"
    ],

    "Leverage": [
        "Debt ratio %",
        "Borrowing dependency",
        "Total debt/Total net worth",
        "Current Liabilities/Equity"
    ],

    "Operating Efficiency": [
        "Total Asset Turnover",
        "Cash Flow to Sales",
        "Working Capital to Total Assets",
        "Operating profit per person"
    ]
}

# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("FINPULSE AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Dashboard",
        "Bankruptcy Risk Assessment",
        "Financial Health Score",
        "Cash-Flow Simulator"
    ]
)

st.sidebar.caption(
    "Financial Health Intelligence & Early-Warning System"
)

# -----------------------------------
# EXECUTIVE DASHBOARD
# -----------------------------------

if page == "Executive Dashboard":

    st.title("FINPULSE AI")

    st.subheader(
        "Financial Health Intelligence & Early-Warning System"
    )

    st.write(
        "An analytical platform combining bankruptcy-risk "
        "classification, explainable AI and cash-flow stress simulation."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Companies", "6,819")
    c2.metric("Financial Features", "95")
    c3.metric("Selected Model", "XGBoost")

    st.divider()

    st.subheader("Platform Modules")

    col1, col2, col3 = st.columns(3)

    col1.info(
        "**Risk Assessment**\n\n"
        "Estimate bankruptcy risk using XGBoost."
    )

    col2.info(
        "**Financial Health**\n\n"
        "Analyse four financial dimensions."
    )

    col3.info(
        "**Cash-Flow Simulator**\n\n"
        "Test hypothetical financial stress scenarios."
    )

    st.warning(
        "Research prototype based on historical Taiwanese company data "
        "(1999–2009). It is not validated for Indian businesses."
    )

# -----------------------------------
# BANKRUPTCY RISK ASSESSMENT
# -----------------------------------

elif page == "Bankruptcy Risk Assessment":

    st.title("Bankruptcy Risk Assessment")

    st.write(
        "Upload a CSV containing one company's 95 financial indicators."
    )

    uploaded_file = st.file_uploader(
        "Upload Company Financial Data",
        type=["csv"]
    )

    if uploaded_file:

        company_df = pd.read_csv(uploaded_file)
        company_df.columns = company_df.columns.str.strip()

        missing = [
            col for col in feature_names
            if col not in company_df.columns
        ]

        if missing:

            st.error(
                f"Missing {len(missing)} required features."
            )

            st.write("Missing columns:", missing)

        elif len(company_df) != 1:

            st.error(
                "Please upload exactly one company record."
            )

        else:

            company_data = company_df[feature_names].apply(
                pd.to_numeric,
                errors="coerce"
            )

            if company_data.isnull().any().any():

                st.error(
                    "Your company record contains missing or "
                    "non-numeric financial values."
                )

            elif not np.isfinite(company_data.to_numpy()).all():

                st.error(
                    "Infinite values are not allowed."
                )

            else:

                probability = model.predict_proba(
                    company_data
                )[0, 1]

                prediction = int(probability >= threshold)

                st.subheader("Assessment Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Model Bankruptcy Score",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Decision Threshold",
                    f"{threshold:.2f}"
                )

                if prediction == 1:
                    st.error(
                        "Model classification: Potential bankruptcy risk"
                    )
                else:
                    st.success(
                        "Model classification: Not flagged at the selected threshold"
                    )

                st.progress(float(probability))

                st.caption(
                    "This is a model score, not a calibrated real-world "
                    "probability of bankruptcy."
                )

                # SHAP EXPLAINABILITY

                st.divider()
                st.subheader("SHAP Explainability")

                try:
                    explainer = shap.TreeExplainer(model)

                    shap_values = explainer.shap_values(company_data)

                    if isinstance(shap_values, list):
                        shap_values = shap_values[1]

                    if len(shap_values.shape) == 3:
                        shap_values = shap_values[:, :, 1]

                    contributions = pd.Series(
                        shap_values[0],
                        index=feature_names
                    )

                    top_features = contributions.reindex(
                        contributions.abs()
                        .sort_values(ascending=False)
                        .head(10).index
                    )

                    st.write(
                        "Top 10 financial factors influencing this prediction:"
                    )

                    fig, ax = plt.subplots(figsize=(10, 6))

                    top_features.sort_values().plot(
                        kind="barh",
                        ax=ax
                    )

                    ax.set_xlabel(
                        "SHAP Contribution (Raw Model Output)"
                    )

                    ax.set_ylabel("Financial Features")

                    ax.set_title(
                        "Top 10 SHAP Feature Contributions"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    st.caption(
                        "Positive values push the model towards "
                        "the bankruptcy-risk class. Negative values "
                        "push it away. SHAP contributions explain "
                        "the model output, not causation."
                    )

                except Exception as e:
                    st.error(f"SHAP explanation error: {e}")

# -----------------------------------
# FINANCIAL HEALTH SCORE
# -----------------------------------

elif page == "Financial Health Score":

    st.title("Financial Health Analysis")

    st.write(
        "Enter the selected financial indicators for one company."
    )

    input_values = {}

    with st.form("health_form"):

        for category, features in health_features.items():

            st.subheader(category)

            columns = st.columns(2)

            for i, feature in enumerate(features):

                with columns[i % 2]:

                    input_values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f"
                    )

        submitted = st.form_submit_button(
            "Calculate Financial Health"
        )

    if submitted:

        category_scores = {}

        for category, features in health_features.items():

            scores = []

            for feature in features:

                percentile = np.mean(
                    reference[feature].values <= input_values[feature]
                ) * 100

                if category == "Leverage":
                    percentile = 100 - percentile

                scores.append(percentile)

            category_scores[category] = np.mean(scores)

        overall_score = np.mean(
            list(category_scores.values())
        )

        st.subheader("Financial Health Results")

        st.metric(
            "Financial Health Score",
            f"{overall_score:.2f}/100"
        )

        st.bar_chart(
            pd.Series(category_scores)
        )

        st.caption(
            "This is an experimental percentile-based score, "
            "not a validated credit rating."
        )

# -----------------------------------
# CASH-FLOW SIMULATOR
# -----------------------------------

elif page == "Cash-Flow Simulator":

    st.title("Cash-Flow Stress Simulator")

    st.write(
        "Enter hypothetical monthly business figures."
    )

    col1, col2 = st.columns(2)

    with col1:

        opening_cash = st.number_input(
            "Opening Cash Balance (₹)",
            min_value=0.0,
            value=500000.0
        )

        monthly_revenue = st.number_input(
            "Monthly Cash Collections (₹)",
            min_value=0.0,
            value=300000.0
        )

        operating_expenses = st.number_input(
            "Operating Expenses (₹)",
            min_value=0.0,
            value=180000.0
        )

    with col2:

        loan_repayments = st.number_input(
            "Monthly Loan Repayments (₹)",
            min_value=0.0,
            value=40000.0
        )

        other_expenses = st.number_input(
            "Other Monthly Outflows (₹)",
            min_value=0.0,
            value=20000.0
        )

        months = st.slider(
            "Simulation Period (Months)",
            min_value=1,
            max_value=24,
            value=6
        )

    revenue_drop = st.slider(
        "Revenue Decline (%)",
        min_value=0,
        max_value=80,
        value=20
    )

    expense_increase = st.slider(
        "Operating Expense Increase (%)",
        min_value=0,
        max_value=100,
        value=15
    )

    if st.button("Run Cash-Flow Simulation"):

        scenarios = {
            "Base Case": (1.0, 1.0),
            "Revenue Stress": (
                1 - revenue_drop / 100, 1.0
            ),
            "Expense Stress": (
                1.0, 1 + expense_increase / 100
            ),
            "Combined Stress": (
                1 - revenue_drop / 100,
                1 + expense_increase / 100
            )
        }

        chart_data = {}
        summaries = []

        for name, (revenue_factor, expense_factor) in scenarios.items():

            cash = opening_cash
            balances = []

            for month in range(1, months + 1):

                inflow = monthly_revenue * revenue_factor

                outflow = (
                    operating_expenses * expense_factor
                    + loan_repayments
                    + other_expenses
                )

                cash += inflow - outflow
                balances.append(cash)

            chart_data[name] = balances

            summaries.append({
                "Scenario": name,
                "Final Cash": cash,
                "Minimum Cash": min(balances),
                "Negative Cash Months": sum(
                    balance < 0 for balance in balances
                )
            })

        summary_df = pd.DataFrame(summaries)

        st.subheader("Scenario Comparison")

        st.dataframe(
            summary_df.style.format({
                "Final Cash": "₹{:,.2f}",
                "Minimum Cash": "₹{:,.2f}"
            }),
            use_container_width=True
        )

        st.subheader("Cash Balance Projection")

        chart_df = pd.DataFrame(
            chart_data,
            index=range(1, months + 1)
        )

        chart_df.index.name = "Month"

        st.line_chart(chart_df)

        st.caption(
            "Simulation assumes constant monthly collections and "
            "outflows within each scenario. It is not a cash-flow forecast."
        )

# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "FINPULSE AI | Academic research prototype | "
    "Informational use only. Not financial advice."
)
