
import pandas as pd
import streamlit as st
from model_loader import MODELS
from prediction import predict_customer_churn


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("Customer Churn")
st.sidebar.caption("Prediction & Explainability Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Prediction",
        "Explainability",
        "Model Performance",
        "Robustness Analysis"
    ]
)

st.sidebar.divider()
st.sidebar.success("3 Models Loaded")

# ============================================================
# Overview Page
# ============================================================


if page == "Overview":

    # ========================================================
    # 1. Project Introduction
    # ========================================================

    st.title("Customer Churn Prediction Dashboard")

    st.markdown(
        """
        **An Explainable and Robust Machine Learning Framework
        for Customer Churn Prediction**

        This dashboard presents a machine learning framework
        for predicting customer churn, interpreting model
        predictions using Explainable AI (SHAP), and evaluating
        model robustness under different experimental conditions.
        """
    )

    st.divider()

    # ========================================================
    # 2. Dataset Overview
    # ========================================================

    st.subheader("Dataset Overview")

    st.caption("IBM Telco Customer Churn Dataset")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", "7,032")
    col2.metric("Churn Customers", "1,869")
    col3.metric("Non-Churn Customers", "5,163")
    col4.metric("Churn Rate", "26.58%")

    st.divider()

    # ========================================================
    # 3. Research Objectives
    # ========================================================

    st.subheader("Research Objectives")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 01")
        st.markdown("**Churn Prediction**")
        st.write(
            "Develop and evaluate machine learning models "
            "to identify customers who are likely to churn."
        )

    with col2:
        st.markdown("### 02")
        st.markdown("**Explainable AI**")
        st.write(
            "Apply SHAP to understand global feature importance "
            "and individual customer predictions."
        )

    with col3:
        st.markdown("### 03")
        st.markdown("**Model Robustness**")
        st.write(
            "Evaluate prediction performance and explanation "
            "stability under different experimental conditions."
        )

    st.divider()

    # ========================================================
    # 4. Machine Learning Models
    # ========================================================

    st.subheader("Machine Learning Models")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**Logistic Regression**")
        st.caption("Linear classification model")

    with col2:
        st.info("**Random Forest**")
        st.caption("Ensemble learning model")

    with col3:
        st.info("**XGBoost**")
        st.caption("Gradient boosting model")

    st.divider()

    # ========================================================
    # 5. System Workflow
    # ========================================================

    st.subheader("System Workflow")

    workflow = [
        "Data Preprocessing",
        "Model Training",
        "Customer Prediction",
        "SHAP Explainability",
        "Robustness Evaluation"
    ]

    cols = st.columns(5)

    for col, step in zip(cols, workflow):
        with col:
            st.markdown(
                f"""
                <div style="
                    background-color: #EAF2F8;
                    padding: 14px 8px;
                    border-radius: 8px;
                    text-align: center;
                    min-height: 85px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #1F3A5F;
                    font-weight: 600;
                ">
                    {step}
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # ========================================================
    # 6. Model Status
    # ========================================================

    st.subheader("Model Status")

    status_cols = st.columns(3)

    for col, model_name in zip(status_cols, MODELS):
        with col:
            st.success(f"{model_name} loaded")

    st.divider()

    st.caption(
        "Final Year Project | Customer Churn Prediction | "
        "Faculty of Computing and Informatics, UMS"
    )


# ============================================================
# Other Pages - Temporary Placeholders
# ============================================================


elif page == "Customer Prediction":

    import pandas as pd
    from prediction import predict_customer_churn
    from dataset_loader import load_customer_dataset

    st.title("Customer Churn Prediction")

    st.write(
        "Predict the likelihood of customer churn "
        "using optimized machine learning models."
    )

    st.divider()

    # ========================================================
    # Model Selection
    # ========================================================

    st.subheader("Select Machine Learning Model")

    selected_model = st.selectbox(
        "Choose Model",
        [
            "Logistic Regression",
            "Random Forest",
            "XGBoost"
        ]
    )

    st.divider()

    # ========================================================
    # Customer Input Mode
    # ========================================================

    st.subheader("Select Customer Input Mode")

    input_mode = st.radio(
        "Choose how to provide customer information:",
        [
            "Existing Customer",
            "New Customer"
        ],
        horizontal=True
    )

    submitted = False
    customer = None
    actual_churn = None

    # ========================================================
    # Mode 1: Existing Customer
    # ========================================================

    if input_mode == "Existing Customer":

        st.subheader("Select Existing Customer")

        try:

            df = load_customer_dataset()

            
            # ========================================================
            # Customer Search & Filter
            # ========================================================

            st.subheader("Search & Filter Customers")

            col1, col2 = st.columns(2)

            with col1:

                search_id = st.text_input(
                    "Search Customer ID",
                    placeholder="Enter Customer ID"
                )

                contract_filter = st.selectbox(
                    "Filter by Contract",
                    ["All", "Month-to-month", "One year", "Two year"]
                )

            with col2:

                internet_filter = st.selectbox(
                    "Filter by Internet Service",
                    ["All", "DSL", "Fiber optic", "No"]
                )

                churn_filter = st.selectbox(
                    "Filter by Actual Churn Status",
                    ["All", "Yes", "No"]
                )


            # Apply filters
            filtered_df = df.copy()

            if search_id.strip():

                filtered_df = filtered_df[
                    filtered_df["customerID"].str.contains(
                        search_id.strip(),
                        case=False,
                        na=False
                    )
                ]

            if contract_filter != "All":

                filtered_df = filtered_df[
                    filtered_df["Contract"] == contract_filter
                ]

            if internet_filter != "All":

                filtered_df = filtered_df[
                    filtered_df["InternetService"] == internet_filter
                ]

            if churn_filter != "All":

                filtered_df = filtered_df[
                    filtered_df["Churn"] == churn_filter
                ]


            st.metric(
                "Matching Customers",
                f"{len(filtered_df):,}"
            )


            if filtered_df.empty:

                st.warning("No customers found. Please adjust your filters.")

                selected_customer_id = None

            else:

                selected_customer_id = st.selectbox(
                    "Choose Customer ID",
                    filtered_df["customerID"].tolist()
                )


            if selected_customer_id is not None:

                selected_row = filtered_df[
                    filtered_df["customerID"] == selected_customer_id
                ].iloc[0]

                st.write("### Customer Information")

                customer_display = selected_row.drop(
                    ["customerID", "Churn"]
                )

                st.dataframe(
                    customer_display.to_frame(name="Customer Value"),
                    use_container_width=True
                )

                with st.form(key="existing_customer_prediction_form"):

                    submitted = st.form_submit_button(
                        "Predict Customer Churn",
                        use_container_width=True
                    )

                if submitted:

                    customer = selected_row.drop(
                        ["customerID", "Churn"]
                    ).to_dict()

                    customer["SeniorCitizen"] = str(
                        customer["SeniorCitizen"]
                    )

                    customer["TotalCharges"] = float(
                        customer["TotalCharges"]
                    )

                    actual_churn = selected_row["Churn"]
                    
        except Exception as e:

            st.error(
                f"Unable to load customer dataset: {e}"
            )

    # ========================================================
    # Mode 2: New Customer
    # ========================================================

    else:

        st.subheader("Enter New Customer Information")

        with st.form(key="new_customer_prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                gender = st.selectbox(
                    "Gender",
                    ["Female", "Male"]
                )

                senior = st.selectbox(
                    "Senior Citizen",
                    ["0", "1"]
                )

                partner = st.selectbox(
                    "Partner",
                    ["Yes", "No"]
                )

                dependents = st.selectbox(
                    "Dependents",
                    ["Yes", "No"]
                )

                tenure = st.number_input(
                    "Tenure (Months)",
                    min_value=0,
                    max_value=100,
                    value=12
                )

                phone = st.selectbox(
                    "Phone Service",
                    ["Yes", "No"]
                )

                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["No", "Yes", "No phone service"]
                )

                internet = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"]
                )

                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No", "No internet service"]
                )

                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No", "No internet service"]
                )

            with col2:

                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No", "No internet service"]
                )

                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No", "No internet service"]
                )

                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"]
                )

                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No", "No internet service"]
                )

                contract = st.selectbox(
                    "Contract",
                    [
                        "Month-to-month",
                        "One year",
                        "Two year"
                    ]
                )

                paperless = st.selectbox(
                    "Paperless Billing",
                    ["Yes", "No"]
                )

                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )

                monthly_charges = st.number_input(
                    "Monthly Charges",
                    min_value=0.0,
                    value=75.35
                )

                total_charges = st.number_input(
                    "Total Charges",
                    min_value=0.0,
                    value=900.50
                )

            submitted = st.form_submit_button(
                "Predict Customer Churn",
                use_container_width=True
            )

        if submitted:

            customer = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }

    
    # ========================================================
    # Risk Level Helper
    # ========================================================

    def get_risk_level(probability):

        if probability < 0.30:
            return "Low Risk"

        elif probability < 0.60:
            return "Medium Risk"

        else:
            return "High Risk"

    # ========================================================
    # Single Model Prediction
    # ========================================================

    if submitted and customer is not None:

        st.session_state["customer_data"] = customer
        st.session_state["customer_source"] = input_mode
        st.session_state["actual_churn"] = actual_churn

        try:

            result = predict_customer_churn(
                customer,
                selected_model
            )

            st.divider()
            st.subheader("Customer Prediction Result")

            churn_probability = result["churn_probability"]
            no_churn_probability = result["no_churn_probability"]

            risk_level = get_risk_level(churn_probability)

            # Prediction result
            col1, col2 = st.columns(2)

            with col1:

                st.markdown("##### Predicted Outcome")

                if result["prediction"] == 1:
                    st.error("Customer Likely to Churn")
                else:
                    st.success("Customer Likely to Stay")

            with col2:

                st.markdown("##### Customer Risk Level")

                if risk_level == "High Risk":
                    st.error(risk_level)

                elif risk_level == "Medium Risk":
                    st.warning(risk_level)

                else:
                    st.success(risk_level)

            st.caption(f"Model Used: {result['model']}")

            st.divider()

            # Probability metrics
            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{churn_probability:.2%}"
            )

            col2.metric(
                "No Churn Probability",
                f"{no_churn_probability:.2%}"
            )

            # Probability visualization
            st.subheader("Prediction Probability")

            st.write(
                f"**Churn Probability — {churn_probability:.2%}**"
            )

            st.progress(churn_probability)

            st.write(
                f"**No Churn Probability — {no_churn_probability:.2%}**"
            )

            st.progress(no_churn_probability)

            st.caption(
                "Risk levels are dashboard-defined categories: "
                "Low (<30%), Medium (30%–59.99%), "
                "High (60% and above). "
                "Probability estimates are not guarantees of actual churn."
            )

            # Actual status for existing customers
            if input_mode == "Existing Customer":

                st.divider()
                st.subheader("Actual Customer Status")

                if actual_churn == "Yes":
                    st.info("Actual Status: Churn")
                else:
                    st.info("Actual Status: No Churn")

                if result["prediction"] == 1:
                    predicted_label = "Yes"
                else:
                    predicted_label = "No"

                if predicted_label == actual_churn:
                    st.success("Prediction matches actual status.")
                else:
                    st.warning("Prediction differs from actual status.")

                st.caption(
                    "Actual status is displayed for evaluation only "
                    "and is not used as a model input."
                )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

    # ========================================================
    # Independent Model Comparison
    # ========================================================

    st.divider()

    st.subheader("Model Comparison")

    st.write(
        "Compare the predictions of all three optimized "
        "machine learning models using the same customer information."
    )

    compare_button = st.button(
        "Compare All Models",
        use_container_width=True
    )

    if compare_button:

        if (
            "customer_data" not in st.session_state
            or st.session_state["customer_data"] is None
        ):

            st.warning(
                "Please submit customer information first."
            )

        else:

            try:

                customer = st.session_state["customer_data"]

                model_names = [
                    "Logistic Regression",
                    "Random Forest",
                    "XGBoost"
                ]

                comparison_results = []

                for model_name in model_names:

                    result = predict_customer_churn(
                        customer,
                        model_name
                    )

                    comparison_results.append(result)

                st.divider()
                st.subheader("Model Prediction Results")

                # Three model result cards
                cols = st.columns(3)

                for col, result in zip(
                    cols, comparison_results
                ):

                    with col:

                        st.markdown(f"**{result['model']}**")

                        if result["prediction"] == 1:
                            st.error("Likely to Churn")
                        else:
                            st.success("Likely to Stay")

                        st.metric(
                            "Churn Probability",
                            f"{result['churn_probability']:.2%}"
                        )

                        risk = get_risk_level(
                            result["churn_probability"]
                        )

                        st.caption(f"Risk Level: {risk}")

                        st.progress(
                            result["churn_probability"]
                        )

                # Comparison table
                comparison_df = pd.DataFrame({

                    "Model": [
                        r["model"]
                        for r in comparison_results
                    ],

                    "Prediction": [
                        r["prediction_label"]
                        for r in comparison_results
                    ],

                    "Churn Probability": [
                        r["churn_probability"]
                        for r in comparison_results
                    ],

                    "No Churn Probability": [
                        r["no_churn_probability"]
                        for r in comparison_results
                    ],

                    "Risk Level": [
                        get_risk_level(r["churn_probability"])
                        for r in comparison_results
                    ]

                })

                st.divider()
                st.subheader("Detailed Comparison")

                display_df = comparison_df.copy()

                display_df["Churn Probability"] = (
                    display_df["Churn Probability"].map(
                        lambda x: f"{x:.2%}"
                    )
                )

                display_df["No Churn Probability"] = (
                    display_df["No Churn Probability"].map(
                        lambda x: f"{x:.2%}"
                    )
                )

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Churn probability chart
                st.subheader(
                    "Churn Probability Comparison"
                )

                chart_df = comparison_df.set_index("Model")[
                    ["Churn Probability"]
                ]

                st.bar_chart(chart_df)

                # Model agreement
                st.divider()
                st.subheader("Model Agreement")

                churn_votes = sum(
                    r["prediction"]
                    for r in comparison_results
                )

                no_churn_votes = 3 - churn_votes

                col1, col2 = st.columns(2)

                col1.metric(
                    "Models Predicting Churn",
                    f"{churn_votes}/3"
                )

                col2.metric(
                    "Models Predicting No Churn",
                    f"{no_churn_votes}/3"
                )

                if churn_votes == 3:
                    st.warning(
                        "All three models predict customer churn."
                    )

                elif churn_votes == 0:
                    st.success(
                        "All three models predict no customer churn."
                    )

                else:
                    st.info(
                        "The models produce different predictions. "
                        "Consider reviewing the individual probabilities "
                        "and SHAP explanations."
                    )

            except Exception as e:

                st.error(
                    f"Model comparison failed: {e}"
                )




elif page == "Explainability":

    import matplotlib.pyplot as plt
    import shap

    from shap_explainer import (
        load_global_feature_importance,
        load_combined_feature_rankings,
        get_global_plot_path,
        get_individual_shap_result,
        get_local_feature_contributions
    )

    st.title("SHAP Model Explainability")

    st.write(
        "Understand overall model behaviour and "
        "individual customer predictions using SHAP."
    )

    models = [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ]

    # ========================================================
    # GLOBAL EXPLANATION
    # ========================================================

    st.divider()
    st.header("1. Global Explanation")

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        models,
        key="global_shap_model"
    )

    importance_df = load_global_feature_importance(
        selected_model
    )

    st.subheader("Global Feature Importance")

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("SHAP Bar Plot")
        st.image(
            str(get_global_plot_path(selected_model, "bar")),
            use_container_width=True
        )

    with col2:
        st.subheader("SHAP Beeswarm Plot")
        st.image(
            str(get_global_plot_path(selected_model, "beeswarm")),
            use_container_width=True
        )

        
    # ============================================================
    # Combined SHAP Feature Rankings
    # ============================================================

    st.divider()

    st.header("2. Cross-Model Feature Comparison")

    combined_df = load_combined_feature_rankings()

    # Sort features by average ranking
    combined_df = combined_df.sort_values(
        by="Average_Rank",
        ascending=True
    ).reset_index(drop=True)

    # ------------------------------------------------------------
    # Top 10 Overall Important Features
    # ------------------------------------------------------------

    st.subheader("Top 10 Overall Important Features")

    st.write(
        "Features are ranked based on their average SHAP importance "
        "rank across Logistic Regression, Random Forest and XGBoost."
    )

    top_10_features = combined_df.head(10).copy()

    st.dataframe(
        top_10_features,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------------
    # Complete Feature Rankings
    # ------------------------------------------------------------

    with st.expander("View Complete Feature Rankings (All 30 Features)"):

        st.write(
            "The complete ranking provides a detailed comparison "
            "of feature importance across all three models."
        )

        st.dataframe(
            combined_df,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "A lower Average Rank indicates greater overall feature "
        "importance across the three machine learning models."
    )

    # ========================================================
    # LOCAL EXPLANATION
    # ========================================================

    st.divider()
    st.header("2. Local Explanation")

    if "customer_data" not in st.session_state:

        st.warning(
            "Please go to Customer Prediction and "
            "submit customer information first."
        )

    else:

        customer = st.session_state["customer_data"]
        customer_source = st.session_state.get(
            "customer_source", "Unknown"
        )

        actual_churn = st.session_state.get(
            "actual_churn"
        )

        st.success(
            f"Customer information loaded: {customer_source}"
        )

        st.subheader("Customer Information")

        customer_df = pd.DataFrame(
            list(customer.items()),
            columns=["Feature", "Value"]
        )

        st.dataframe(
            customer_df,
            use_container_width=True,
            hide_index=True
        )

        local_model = st.selectbox(
            "Select Model for Local Explanation",
            models,
            key="local_shap_model"
        )

        if st.button(
            "Generate Local Explanation",
            use_container_width=True
        ):

            try:

                result = get_individual_shap_result(
                    customer,
                    local_model
                )

                explanation = result["shap_values"]

                prediction_result = predict_customer_churn(customer, local_model)

                st.subheader("Customer Churn Prediction")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Prediction",
                        prediction_result["prediction_label"]
                    )

                with col2:
                    st.metric(
                        "Churn Probability",
                        f'{prediction_result["churn_probability"]:.2%}'
                    )

                with col3:
                    st.metric(
                        "No Churn Probability",
                        f'{prediction_result["no_churn_probability"]:.2%}'
                    )

                st.session_state["local_shap_result"] = result

                st.subheader("SHAP Explanation Result")

                st.caption(
                    f"Model: {local_model}"
                )

                st.caption(
                    f"SHAP Source: {result['source']}"
                )

                if result["sample_index"] is not None:
                    st.caption(
                        f"Test Sample Index: {result['sample_index']}"
                    )

                st.caption(
                    f"Output Scale: {result['output_scale']}"
                )

                # Feature Contributions

                # Feature Contributions
                st.subheader("Feature Contributions")

                contributions = get_local_feature_contributions(explanation)

                # Identify contribution direction
                contributions["Impact"] = contributions["SHAP_Value"].apply(
                    lambda x: (
                        "Increases Model Output" if x > 0
                        else "Decreases Model Output" if x < 0
                        else "No Impact"
                    )
                )

                # Display Top 10 features
                top_features = (
                    contributions
                    .sort_values(
                        by="Absolute_SHAP_Value",
                        ascending=False
                    )
                    .head(10)
                )

                st.subheader("Top 10 Feature Contributions")

                st.dataframe(
                    top_features,
                    use_container_width=True,
                    hide_index=True
                )

                # Waterfall Plot

                st.subheader("SHAP Waterfall Plot")

                fig = plt.figure(figsize=(10, 7))

                shap.plots.waterfall(
                    explanation,
                    max_display=15,
                    show=False
                )

                st.pyplot(
                    plt.gcf(),
                    use_container_width=True
                )

                plt.close("all")

                st.caption(
                    "Positive SHAP values increase the model output, "
                    "while negative values decrease it. "
                    "Interpret the output scale according to the selected model."
                )

            except Exception as e:

                st.error(
                    f"Unable to generate Local Explanation: {e}"
                )

    st.divider()

    st.caption(
        "SHAP explanations are based on the selected "
        "machine learning model and customer information."
    )



elif page == "Model Performance":

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from pathlib import Path

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
        precision_recall_curve,
        auc,
        roc_curve,
        confusion_matrix,
        ConfusionMatrixDisplay
    )

    from model_loader import MODELS

    # ========================================================
    # Page Title
    # ========================================================

    st.title("Model Performance Evaluation")

    st.write(
        "Evaluate and compare the performance of three "
        "optimized machine learning models using the "
        "independent test dataset."
    )

    # ========================================================
    # Load Test Dataset
    # ========================================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    X_TEST_PATH = BASE_DIR / "X_test.csv"
    Y_TEST_PATH = BASE_DIR / "y_test.csv"

    if not X_TEST_PATH.exists() or not Y_TEST_PATH.exists():

        st.error(
            "Test dataset files not found. "
            "Please check X_test.csv and y_test.csv "
            "in C:\\Users\\user."
        )

    else:

        X_test = pd.read_csv(X_TEST_PATH)

        y_test_df = pd.read_csv(Y_TEST_PATH)
        y_test = y_test_df.iloc[:, -1].astype(int)

        # ====================================================
        # Model Evaluation
        # ====================================================

        model_results = {}
        metrics_list = []

        for model_name, model in MODELS.items():

            y_pred = model.predict(X_test)

            y_prob_all = model.predict_proba(X_test)

            positive_index = list(model.classes_).index(1)

            y_prob = y_prob_all[:, positive_index]

            
            # Calculate AP and AUPRC
            precision_curve, recall_curve, _ = precision_recall_curve(
                y_test,
                y_prob
            )

            ap_score = average_precision_score(
                y_test,
                y_prob
            )

            auprc_score = auc(
                recall_curve,
                precision_curve
            )

            # Collect evaluation metrics
            metrics = {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(
                    y_test, y_pred, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, y_pred, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, y_pred, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
                "AP": ap_score,
                "AUPRC": auprc_score
            }

            metrics_list.append(metrics)

            model_results[model_name] = {
                "prediction": y_pred,
                "probability": y_prob
            }

            metrics_df = pd.DataFrame(metrics_list)


        # ====================================================
        # 1. Overall Performance Metrics
        # ====================================================

        st.divider()

        st.header("1. Overall Model Performance")

        st.write(
            "The following metrics evaluate the predictive "
            "performance of each model on the same test dataset."
        )

        display_df = metrics_df.copy()

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "AP",
            "AUPRC"
        ]

        for col in metric_columns:
            display_df[col] = display_df[col].map(
                lambda x: f"{x:.4f}"
            )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # ====================================================
        # 2. Performance Comparison
        # ====================================================

        st.divider()

        st.header("2. Performance Comparison")

        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            metric_columns,
            key="performance_metric"
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            metrics_df["Model"],
            metrics_df[selected_metric]
        )

        ax.set_title(
            f"Model Comparison - {selected_metric}"
        )

        ax.set_ylabel(selected_metric)
        ax.set_ylim(0, 1.05)

        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.xticks(rotation=10)
        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ====================================================
        # 3. ROC Curve
        # ====================================================

        st.divider()

        st.header("3. ROC Curve Comparison")

        fig, ax = plt.subplots(figsize=(8, 6))

        for model_name, result in model_results.items():

            fpr, tpr, _ = roc_curve(
                y_test,
                result["probability"]
            )

            auc_value = roc_auc_score(
                y_test,
                result["probability"]
            )

            ax.plot(
                fpr,
                tpr,
                label=f"{model_name} (AUC = {auc_value:.4f})"
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random Classifier"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve - Model Comparison")

        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ====================================================
        # 4. Confusion Matrices
        # ====================================================

        st.divider()

        st.header("4. Confusion Matrix Comparison")

        st.write(
            "Confusion matrices show the classification "
            "results for Churn and No Churn customers."
        )

        cols = st.columns(3)

        for i, (model_name, result) in enumerate(
            model_results.items()
        ):

            cm = confusion_matrix(
                y_test,
                result["prediction"],
                labels=[0, 1]
            )

            with cols[i]:

                st.subheader(model_name)

                fig, ax = plt.subplots(figsize=(5, 4))

                display = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=["No Churn", "Churn"]
                )

                display.plot(
                    ax=ax,
                    cmap="Blues",
                    values_format="d",
                    colorbar=False
                )

                ax.set_title(model_name)

                plt.tight_layout()

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

        # ====================================================
        # 5. Evaluation Summary
        # ====================================================

        st.divider()

        st.header("5. Evaluation Summary")

        best_auc = metrics_df.loc[
            metrics_df["ROC-AUC"].idxmax()
        ]

        best_f1 = metrics_df.loc[
            metrics_df["F1-score"].idxmax()
        ]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Highest ROC-AUC",
                best_auc["Model"],
                f'{best_auc["ROC-AUC"]:.4f}'
            )

        with col2:
            st.metric(
                "Highest F1-score",
                best_f1["Model"],
                f'{best_f1["F1-score"]:.4f}'
            )

        st.caption(
            "All evaluation metrics are calculated using "
            "the same independent test dataset."
        )



elif page == "Robustness Analysis":

    from pathlib import Path
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import streamlit as st


    # ============================================================
    # 1. CONFIGURATION
    # ============================================================
    
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    OUTPUT_DIRS = [
        BASE_DIR / "01_random_seed",
        BASE_DIR / "03_gaussian_noise",
        BASE_DIR / "04_feature_corruption",
        BASE_DIR / "05_shap_stability_quantification",
        BASE_DIR / "feature_rankings",
        BASE_DIR / "logs",
        BASE_DIR / "metrics",
        BASE_DIR / "plots 2",
        BASE_DIR / "plots 3",
    ]

    st.title("Robustness Analysis")
    st.write(
        "Evaluate the predictive robustness and explanation "
        "stability of Logistic Regression, Random Forest, "
        "and XGBoost under different experimental conditions."
    )

    MODEL_ORDER = [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ]

    SCENARIOS = {
        "Random Seed Variation": "random_seed",
        "Class Imbalance": "class_imbalance",
        "Gaussian Noise": "gaussian_noise",
        "Feature Corruption": "feature_corruption"
    }

    # ============================================================
    # 2. AUTOMATIC CSV DISCOVERY
    # ============================================================
    
    def find_csv(keyword):
    
        matches = []
    
        for directory in OUTPUT_DIRS:
    
            if directory.exists():
    
                matches.extend([
                    path
                    for path in directory.rglob("*.csv")
                    if keyword.lower() in path.stem.lower()
                ])
    
        return matches[0] if matches else None

    FILE_KEYWORDS = {
        "random_seed": "random_seed_prediction_metrics",
        "class_imbalance": "class_imbalance_prediction_metrics",
        "gaussian_noise": "gaussian_noise_prediction_metrics",
        "feature_corruption": "feature_corruption_prediction_metrics",
        "shap": "shap_stability_all_conditions"
    }

    DATA = {}

    for key, keyword in FILE_KEYWORDS.items():
        file_path = find_csv(keyword)

        if file_path is not None:
            try:
                DATA[key] = pd.read_csv(file_path)
            except Exception as error:
                st.error(
                    f"Unable to read {file_path.name}: {error}"
                )

    missing_files = [
        key for key in FILE_KEYWORDS
        if key not in DATA
    ]

    if missing_files:
        st.warning(
            "Some CSV files could not be located. "
            "Please check the filenames and output folders: "
            + ", ".join(missing_files)
        )

    # ============================================================
    # 3. HELPER FUNCTIONS
    # ============================================================

    def normalize_name(value):
        return (
            str(value)
            .lower()
            .replace("_", "")
            .replace("-", "")
            .replace(" ", "")
        )

    def find_column(df, candidates):
        normalized_columns = {
            normalize_name(column): column
            for column in df.columns
        }

        for candidate in candidates:
            key = normalize_name(candidate)

            if key in normalized_columns:
                return normalized_columns[key]

        return None

    def get_model_column(df):
        return find_column(
            df,
            ["Model", "ModelName", "Classifier"]
        )

    def get_scenario_column(df):
        return find_column(
            df,
            [
                "ScenarioFamily",
                "Scenario",
                "ExperimentFamily"
            ]
        )

    def get_metric_column(df, metric):
        aliases = {
            "Accuracy": ["Accuracy"],
            "Precision": ["Precision"],
            "Recall": ["Recall"],
            "F1-score": ["F1", "F1Score"],
            "ROC-AUC": ["ROC_AUC", "ROCAUC"],
            "AUPRC": ["AUPRC", "PR_AUC"]
        }

        return find_column(df, aliases[metric])

    def get_condition_column(df, scenario):
        candidates = {
            "random_seed": [
                "Seed",
                "RandomSeed",
                "ConditionLabel",
                "ExperimentID"
            ],
            "class_imbalance": [
                "ReductionPercent",
                "MinorityReductionPercent",
                "ReductionLevel",
                "ConditionLabel",
                "ExperimentID"
            ],
            "gaussian_noise": [
                "NoiseLevel",
                "NoiseScale",
                "GaussianNoiseLevel",
                "ConditionLabel",
                "ExperimentID"
            ],
            "feature_corruption": [
                "CorruptionLevel",
                "CorruptionRate",
                "CorruptionPercent",
                "ConditionLabel",
                "ExperimentID"
            ]
        }

        return find_column(df, candidates[scenario])

    def clean_model_names(df):
        df = df.copy()

        model_col = get_model_column(df)

        if model_col is not None:
            df[model_col] = (
                df[model_col]
                .astype(str)
                .str.strip()
            )

        return df

    def render_performance_section(
        scenario,
        display_name
    ):

        st.subheader(display_name)

        if scenario not in DATA:
            st.info(
                f"Prediction metrics CSV for {display_name} "
                "was not found."
            )
            return

        df = clean_model_names(DATA[scenario])

        model_col = get_model_column(df)
        condition_col = get_condition_column(df, scenario)

        if model_col is None:
            st.error("Model column was not found in the CSV.")
            return

        if condition_col is None:
            st.error(
                "Experiment condition column was not found."
            )
            st.write("Available columns:", list(df.columns))
            return

        metric_options = [
            metric for metric in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC",
                "AUPRC"
            ]
            if get_metric_column(df, metric) is not None
        ]

        if not metric_options:
            st.error("No supported performance metrics found.")
            return

        selected_metric = st.selectbox(
            "Select Performance Metric",
            metric_options,
            key=f"{scenario}_metric"
        )

        metric_col = get_metric_column(
            df,
            selected_metric
        )

        available_models = [
            model for model in MODEL_ORDER
            if model in df[model_col].unique()
        ]

        selected_models = st.multiselect(
            "Select Models",
            available_models,
            default=available_models,
            key=f"{scenario}_models"
        )

        filtered = df[
            df[model_col].isin(selected_models)
        ].copy()

        st.markdown("#### Performance Comparison")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------------
        # Performance chart
        # --------------------------------------------------------

        st.markdown(
            f"#### {selected_metric} Across Conditions"
        )

        chart_data = filtered[
            [condition_col, model_col, metric_col]
        ].copy()

        chart_data[metric_col] = pd.to_numeric(
            chart_data[metric_col],
            errors="coerce"
        )

        pivot_data = chart_data.pivot_table(
            index=condition_col,
            columns=model_col,
            values=metric_col,
            aggfunc="mean"
        )

        if not pivot_data.empty:
            fig, ax = plt.subplots(figsize=(10, 5))

            for model in selected_models:
                if model in pivot_data.columns:
                    ax.plot(
                        range(len(pivot_data)),
                        pivot_data[model],
                        marker="o",
                        linewidth=2,
                        label=model
                    )

            ax.set_xticks(range(len(pivot_data)))
            ax.set_xticklabels(
                pivot_data.index.astype(str),
                rotation=30,
                ha="right"
            )

            ax.set_xlabel("Experimental Condition")
            ax.set_ylabel(selected_metric)
            ax.set_title(
                f"{selected_metric} Comparison"
            )
            ax.legend()
            ax.grid(alpha=0.3)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # --------------------------------------------------------
        # SHAP stability for the selected scenario
        # --------------------------------------------------------

        render_scenario_shap(scenario)

    # ============================================================
    # 4. SHAP SUMMARY DATA
    # ============================================================

    overall_shap = pd.DataFrame([
        {
            "ScenarioFamily": "class_imbalance",
            "ModelsRepresented": 3,
            "ConditionsCompared": 9,
            "JaccardMean": 0.925926,
            "JaccardSD": 0.091038,
            "SpearmanMean": 0.973897,
            "SpearmanSD": 0.016751,
            "FeatureCoverageMean": 1.0
        },
        {
            "ScenarioFamily": "feature_corruption",
            "ModelsRepresented": 3,
            "ConditionsCompared": 3,
            "JaccardMean": 1.0,
            "JaccardSD": 0.0,
            "SpearmanMean": 0.997479,
            "SpearmanSD": 0.003980,
            "FeatureCoverageMean": 1.0
        },
        {
            "ScenarioFamily": "gaussian_noise",
            "ModelsRepresented": 3,
            "ConditionsCompared": 3,
            "JaccardMean": 1.0,
            "JaccardSD": 0.0,
            "SpearmanMean": 0.999604,
            "SpearmanSD": 0.000607,
            "FeatureCoverageMean": 1.0
        },
        {
            "ScenarioFamily": "random_seed",
            "ModelsRepresented": 3,
            "ConditionsCompared": 3,
            "JaccardMean": 0.878788,
            "JaccardSD": 0.090909,
            "SpearmanMean": 0.976072,
            "SpearmanSD": 0.020378,
            "FeatureCoverageMean": 1.0
        }
    ])

    model_shap = pd.DataFrame([
        ["class_imbalance", "Logistic Regression", 9, 1, 0, 1, 0.960994, 0.018524, 0.964850, 1, 9],
        ["class_imbalance", "Random Forest", 9, 0.939394, 0.090909, 1, 0.986405, 0.008071, 0.989321, 1, 9],
        ["class_imbalance", "XGBoost", 9, 0.838384, 0.060606, 0.818182, 0.974292, 0.011839, 0.973749, 1, 9],

        ["feature_corruption", "Logistic Regression", 3, 1, 0, 1, 0.993474, 0.005157, 0.994216, 1, 3],
        ["feature_corruption", "Random Forest", 3, 1, 0, 1, 0.999258, 0.000680, 0.999110, 1, 3],
        ["feature_corruption", "XGBoost", 3, 1, 0, 1, 0.999703, 0.000257, 0.999555, 1, 3],

        ["gaussian_noise", "Logistic Regression", 3, 1, 0, 1, 1, 0, 1, 1, 3],
        ["gaussian_noise", "Random Forest", 3, 1, 0, 1, 0.999110, 0.000890, 0.999110, 1, 3],
        ["gaussian_noise", "XGBoost", 3, 1, 0, 1, 0.999703, 0.000257, 0.999555, 1, 3],

        ["random_seed", "Logistic Regression", 3, 1, 0, 1, 1, 0, 1, 1, 3],
        ["random_seed", "Random Forest", 3, 0.818182, 0, 0.818182, 0.953578, 0.004275, 0.952836, 1, 3],
        ["random_seed", "XGBoost", 3, 0.818182, 0, 0.818182, 0.974638, 0.004688, 0.975083, 1, 3]
    ], columns=[
        "ScenarioFamily",
        "Model",
        "ConditionsCompared",
        "JaccardMean",
        "JaccardSD",
        "JaccardMedian",
        "SpearmanMean",
        "SpearmanSD",
        "SpearmanMedian",
        "FeatureCoverageMean",
        "ConditionsWithFullCoverage"
    ])

    # ============================================================
    # 5. SCENARIO SHAP DETAILS
    # ============================================================

    def render_scenario_shap(scenario):

        st.markdown("#### SHAP Explanation Stability")

        if "shap" not in DATA:
            st.info(
                "Detailed SHAP stability CSV was not found. "
                "The overall and model-level summary tables "
                "are still available below."
            )
            return

        shap_df = DATA["shap"].copy()

        scenario_col = get_scenario_column(shap_df)
        model_col = get_model_column(shap_df)

        if scenario_col is None or model_col is None:
            st.warning(
                "ScenarioFamily or Model column is missing "
                "from the SHAP stability CSV."
            )
            return

        scenario_df = shap_df[
            shap_df[scenario_col].astype(str).str.lower()
            == scenario.lower()
        ].copy()

        if scenario_df.empty:
            st.info(
                "No detailed SHAP records found for this scenario."
            )
            return

        shap_model_col = find_column(
            scenario_df,
            ["Model"]
        )

        selected_shap_model = st.selectbox(
            "Select Model for SHAP Stability",
            MODEL_ORDER,
            key=f"{scenario}_shap_model"
        )

        model_df = scenario_df[
            scenario_df[shap_model_col]
            == selected_shap_model
        ]

        st.dataframe(
            model_df,
            use_container_width=True,
            hide_index=True
        )

        jaccard_col = find_column(
            model_df,
            ["JaccardSimilarity"]
        )

        spearman_col = find_column(
            model_df,
            ["SpearmanRankCorrelation"]
        )

        if jaccard_col and spearman_col:
            st.write(
                "Jaccard Similarity measures the consistency "
                "of Top 10 feature membership. Spearman "
                "Correlation measures the consistency of "
                "feature importance rankings."
            )

    # ============================================================
    # 6. MAIN DASHBOARD TABS
    # ============================================================

    tabs = st.tabs([
        "Random Seed",
        "Class Imbalance",
        "Gaussian Noise",
        "Feature Corruption",
        "Overall SHAP Stability",
        "Model-Level SHAP Stability"
    ])

    with tabs[0]:
        render_performance_section(
            "random_seed",
            "Random Seed Variation"
        )

        st.info(
            "This experiment evaluates whether model performance "
            "and SHAP explanations remain consistent when "
            "different random seeds are used."
        )

    with tabs[1]:
        render_performance_section(
            "class_imbalance",
            "Class Imbalance"
        )

        st.info(
            "This experiment examines the effect of reducing "
            "minority-class training samples on predictive "
            "performance and explanation stability."
        )

    with tabs[2]:
        render_performance_section(
            "gaussian_noise",
            "Gaussian Noise"
        )

        st.info(
            "This experiment evaluates model sensitivity to "
            "increasing levels of Gaussian noise in the input "
            "features."
        )

    with tabs[3]:
        render_performance_section(
            "feature_corruption",
            "Feature Corruption"
        )

        st.info(
            "This experiment evaluates the effect of random "
            "feature swapping on model predictions and "
            "explanation stability."
        )

    # ============================================================
    # 7. OVERALL SHAP STABILITY
    # ============================================================

    with tabs[4]:

        st.subheader("Overall SHAP Stability")

        st.write(
            "Summary of explanation stability across all "
            "experimental scenarios."
        )

        metric_cols = st.columns(4)

        metric_cols[0].metric(
            "Average Jaccard",
            f"{overall_shap['JaccardMean'].mean():.4f}"
        )

        metric_cols[1].metric(
            "Average Spearman",
            f"{overall_shap['SpearmanMean'].mean():.4f}"
        )

        metric_cols[2].metric(
            "Average Feature Coverage",
            f"{overall_shap['FeatureCoverageMean'].mean():.2f}"
        )

        metric_cols[3].metric(
            "Scenarios Evaluated",
            str(len(overall_shap))
        )

        st.markdown("#### Overall Stability Summary")

        st.dataframe(
            overall_shap,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Jaccard Similarity by Scenario")

        jaccard_chart = overall_shap.set_index(
            "ScenarioFamily"
        )[["JaccardMean"]]

        st.bar_chart(jaccard_chart)

        st.markdown("#### Spearman Rank Correlation by Scenario")

        spearman_chart = overall_shap.set_index(
            "ScenarioFamily"
        )[["SpearmanMean"]]

        st.bar_chart(spearman_chart)

        st.markdown("#### Research Findings")

        st.write(
            """
            - Gaussian noise and feature corruption achieved
              a Jaccard Mean of 1.0000, indicating identical
              Top 10 feature membership across the compared
              conditions.

            - Random seed variation produced the lowest
              overall Jaccard Mean of 0.8788, indicating
              some changes in Top 10 feature membership.

            - All four scenarios achieved high Spearman
              correlations, with means above 0.97.

            - Feature coverage remained 1.00 across all
              scenarios, indicating complete feature
              coverage in the stability comparisons.
            """
        )

    # ============================================================
    # 8. MODEL-LEVEL SHAP STABILITY
    # ============================================================

    with tabs[5]:

        st.subheader("Model-Level SHAP Stability")

        selected_scenario = st.selectbox(
            "Select Experimental Scenario",
            [
                "All Scenarios",
                "class_imbalance",
                "feature_corruption",
                "gaussian_noise",
                "random_seed"
            ],
            key="model_shap_scenario"
        )

        display_df = model_shap.copy()

        if selected_scenario != "All Scenarios":
            display_df = display_df[
                display_df["ScenarioFamily"]
                == selected_scenario
            ]

        st.markdown("#### Detailed Model-Level Results")

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Jaccard Similarity by Model")

        jaccard_pivot = display_df.pivot(
            index="ScenarioFamily",
            columns="Model",
            values="JaccardMean"
        )

        st.bar_chart(jaccard_pivot)

        st.markdown("#### Spearman Correlation by Model")

        spearman_pivot = display_df.pivot(
            index="ScenarioFamily",
            columns="Model",
            values="SpearmanMean"
        )

        st.bar_chart(spearman_pivot)

        st.markdown("#### Model-Level Findings")

        st.write(
            """
            - Logistic Regression maintained perfect Top 10
              feature membership across all four scenarios.

            - Random Forest showed some feature membership
              variation under random seed changes and
              class imbalance.

            - XGBoost showed the largest Top 10 feature
              membership variation under class imbalance.

            - All three models maintained identical Top 10
              feature membership under Gaussian noise and
              feature corruption.
            """
        )

    # ============================================================
    # 9. INTERPRETATION
    # ============================================================

    st.divider()

    st.subheader("Overall Robustness Interpretation")

    st.write(
        """
        The robustness experiments evaluate two different
        dimensions of model reliability: predictive robustness
        and explanation stability.

        Predictive robustness describes how well the models
        maintain their predictive performance under different
        experimental conditions. Explanation stability
        describes how consistently the SHAP feature
        contributions and rankings are maintained.

        A model may experience a decline in predictive
        performance while retaining a stable feature
        importance structure. Therefore, stable SHAP
        explanations should not be interpreted as proof
        of unchanged predictive performance or explanation
        correctness.
        """
    )

