import pandas as pd
import mlflow
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import argparse
import os

def train_advance(data_path):
    # ==========================
    # Load dataset
    # ==========================
    df = pd.read_csv(data_path)
    X = df["clean_text"].astype(str)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ==========================
    # Feature extraction
    # ==========================
    tfidf = TfidfVectorizer(max_features=3000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # ==========================
    # Enable MLflow AUTologging
    # ==========================
    mlflow.autolog()

    # ==========================
    # Training with GridSearch
    # ==========================
    with mlflow.start_run(run_name="RandomForest_Autolog_Training"):

        rf = RandomForestClassifier(random_state=42)

        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5]
        }

        grid_search = GridSearchCV(
            rf,
            param_grid=param_grid,
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )

        grid_search.fit(X_train_tfidf, y_train)

        best_model = grid_search.best_estimator_

        # ==========================
        # Evaluation
        # ==========================
        y_pred = best_model.predict(X_test_tfidf)

        # ==========================
        # Artifact: Confusion Matrix
        # ==========================
        os.makedirs("artifacts", exist_ok=True)

        plt.figure(figsize=(6, 5))
        ConfusionMatrixDisplay.from_estimator(
            best_model,
            X_test_tfidf,
            y_test,
            cmap="Blues"
        )
        plt.title("Confusion Matrix - Spam Detection")
        plt.savefig("artifacts/confusion_matrix.png", bbox_inches="tight")
        plt.close()

        return best_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default="membangun_model/spam_email_dataset_cleaned.csv"
    )
    args = parser.parse_args()

    # Local MLflow tracking (default)
    mlflow.set_tracking_uri("file:./mlruns")

    train_advance(args.data_path)