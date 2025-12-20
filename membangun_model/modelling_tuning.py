import pandas as pd
import mlflow
import dagshub
import os
import argparse
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

# =============================
# DagsHub + MLflow Integration
# =============================
dagshub.init(
    repo_owner="devilk1d",
    repo_name="SMSML_Ibnu-Dwito-Abimanyu",
    mlflow=True
)

# =============================
# Training Function
# =============================
def train_advance(data_path):
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    X = df["clean_text"].astype(str)
    y = df["label"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # TF-IDF Vectorization
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=3000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # =============================
    # MLflow Run
    # =============================
    with mlflow.start_run(run_name="RandomForest_Tuning_Autolog"):
        # 🔥 REQUIRED: General Autologging
        mlflow.autolog()

        print("Training model with GridSearchCV...")

        rf = RandomForestClassifier(random_state=42)

        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5]
        }

        grid_search = GridSearchCV(
            rf,
            param_grid,
            cv=3,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train_tfidf, y_train)
        best_model = grid_search.best_estimator_

        # =============================
        # ARTIFACTS (MANUAL LOGGING)
        # =============================
        os.makedirs("artifacts", exist_ok=True)

        # Artifact 1: Confusion Matrix
        print("Saving confusion matrix...")
        plt.figure(figsize=(8, 6))
        ConfusionMatrixDisplay.from_estimator(
            best_model,
            X_test_tfidf,
            y_test,
            cmap="Blues",
            values_format="d"
        )
        plt.title("Confusion Matrix - Spam Detection")
        cm_path = "artifacts/confusion_matrix.png"
        plt.savefig(cm_path, dpi=120, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(cm_path)

        # Artifact 2: Classification Report
        print("Saving classification report...")
        y_pred = best_model.predict(X_test_tfidf)
        report = classification_report(y_test, y_pred)

        report_path = "artifacts/classification_report.txt"
        with open(report_path, "w") as f:
            f.write("Classification Report - Spam Detection\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)
            f.write("\n\nBest Parameters:\n")
            f.write(str(grid_search.best_params_))

        mlflow.log_artifact(report_path)

        # Artifact 3 (bonus): TF-IDF Vectorizer
        print("Saving TF-IDF vectorizer...")
        vectorizer_path = "artifacts/tfidf_vectorizer.pkl"
        joblib.dump(tfidf, vectorizer_path)
        mlflow.log_artifact(vectorizer_path)

        print("\nTraining completed successfully!")
        print("Best Parameters:", grid_search.best_params_)

        return best_model


# =============================
# Main
# =============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train spam detection model with tuning")
    parser.add_argument(
        "--data_path",
        type=str,
        default="membangun_model/spam_email_dataset_cleaned.csv",
        help="Path to cleaned dataset"
    )

    args = parser.parse_args()

    train_advance(args.data_path)