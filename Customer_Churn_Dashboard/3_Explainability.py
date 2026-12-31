
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from shap_explainer import (
    load_global_feature_importance,
    load_combined_feature_rankings,
    get_global_plot_path,
    get_individual_shap_result,
    get_local_feature_contributions
)

st.set_page_config(
    page_title="Explainability",
    page_icon="🔍",
    layout="wide"
)

st.title("Model Explainability")
st.write(
    "Understand the global behaviour of machine learning models "
    "and individual customer predictions using SHAP."
)

# ============================================================
# 1. GLOBAL EXPLANATION
# ============================================================

st.header("1. Global Explanation")

model_name = st.selectbox(
    "Select Machine Learning Model",
    ["Logistic Regression", "Random Forest", "XGBoost"]
)

importance_df = load_global_feature_importance(model_name)

st.subheader("Global Feature Importance")
st.dataframe(importance_df, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("SHAP Bar Plot")
    st.image(
        str(get_global_plot_path(model_name, "bar")),
        use_container_width=True
    )

with col2:
    st.subheader("SHAP Beeswarm Plot")
    st.image(
        str(get_global_plot_path(model_name, "beeswarm")),
        use_container_width=True
    )

st.subheader("Combined Feature Rankings")

combined_df = load_combined_feature_rankings()

st.dataframe(
    combined_df,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# 2. LOCAL EXPLANATION
# ============================================================

st.divider()
st.header("2. Local Explanation")

st.info(
    "Local Explanation uses the customer selected "
    "on the Customer Prediction page."
)

# This section will connect to Customer Prediction
# session state in the next step.
st.warning(
    "Customer selection connection will be added next."
)
