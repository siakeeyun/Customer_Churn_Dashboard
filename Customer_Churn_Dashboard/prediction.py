
from model_loader import get_model
from preprocessing import preprocess_customer_input


def predict_customer_churn(raw_customer, model_name):

    # Step 1: Preprocess raw customer data
    processed_customer = preprocess_customer_input(
        raw_customer
    )

    # Step 2: Load selected trained model
    model = get_model(model_name)

    # Step 3: Predict churn class
    prediction = model.predict(processed_customer)[0]

    # Step 4: Predict churn probability
    probabilities = model.predict_proba(
        processed_customer
    )[0]

    # Find probability corresponding to class 1
    positive_class_index = list(model.classes_).index(1)

    churn_probability = probabilities[
        positive_class_index
    ]

    # Step 5: Return prediction results
    return {
        "model": model_name,
        "prediction": int(prediction),
        "prediction_label": (
            "Churn" if prediction == 1 else "No Churn"
        ),
        "churn_probability": float(churn_probability),
        "no_churn_probability": float(
            probabilities[list(model.classes_).index(0)]
        )
    }
