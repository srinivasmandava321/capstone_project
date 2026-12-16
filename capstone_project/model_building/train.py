# for data manipulation
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
# for model training, tuning, and evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
# for model serialization
import joblib
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("engine-predictive-maintenance-experiment")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# All features are numeric; no categorical encoding needed
numeric_features = ["Engine rpm", "Lub oil pressure", "Fuel pressure",
                    "Coolant pressure", "lub oil temp", "Coolant temp"]

# Scaling isn't required for a tree-based model, but it's kept so the
# pipeline shape stays identical if a scale-sensitive model is swapped in later.
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
)

# Random Forest was selected during experimentation: best test recall (0.687)
# and best F1 (0.711) among Decision Tree, Random Forest, Gradient Boosting
# and XGBoost. "balanced" reweights the Faulty (1) class the same way
# scale_pos_weight did for XGBoost, since recall on class 1 is the priority
# (a missed fault is costlier than a false alarm).
rf_model = RandomForestClassifier(class_weight="balanced", random_state=42)

# Grid kept small so the pipeline runs fast in CI. Widen it for a more
# thorough search if you have the compute budget.
param_grid = {
    "randomforestclassifier__n_estimators": [100, 200],
    "randomforestclassifier__max_depth": [5, 8, 12],
    "randomforestclassifier__min_samples_leaf": [1, 5],
}

model_pipeline = make_pipeline(preprocessor, rf_model)

with mlflow.start_run():
    # Hyperparameter tuning, scored on recall since missed faults (FN) are
    # the costly error here
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="recall", n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their mean test scores
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    mlflow.log_params(grid_search.best_params_)

    best_model = grid_search.best_estimator_
    print("Best params:", grid_search.best_params_)

    # Tune this if you need higher recall; lowering it trades precision for recall
    classification_threshold = 0.5

    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)
    print(classification_report(ytest, y_pred_test))

    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"]
    })

    model_path = "capstone_project/deployment/best_predictive_maintenance_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")
