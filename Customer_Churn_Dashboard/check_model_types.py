from model_loader import MODELS

for model_name, model in MODELS.items():

    print("\nModel:", model_name)
    print("Class:", type(model))
    print("Module:", type(model).__module__)

    print("Has predict_proba:", hasattr(model, "predict_proba"))
    print("Classes:", model.classes_)
    print("Number of features:", model.n_features_in_)


    print("\nModel:", model_name)

    print("Pipeline steps:")

    for step_name, estimator in model.steps:
        print(
            step_name,
            "->",
            type(estimator)
        )