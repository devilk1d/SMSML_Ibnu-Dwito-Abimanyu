# MLflow Manual Logging with Hyperparameter Tuning (Local & DagsHub)
import os
import mlflow
import dagshub
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import json

# --- 1. Konfigurasi MLflow & DagsHub (Gabungan) ---
print("Initializing Combined MLflow (Local + DagsHub)...")

# WAJIB: Atur URI pelacakan ke server LOKAL terlebih dahulu
# Ini memenuhi syarat Basic/Skilled
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Inisialisasi DagsHub, ini akan "membungkus" URI lokal dan me-mirror ke DagsHub
# Ini memenuhi syarat Advanced
dagshub.init(repo_owner='klissh', repo_name='proyek-akhir-mlops', mlflow=True)

# Mulai sesi MLflow. Log akan dikirim ke URI lokal DAN DagsHub
mlflow.start_run()
print("MLflow run started. Logging to both local server and DagsHub.")

# --- Load Data ---
df = pd.read_csv("spam_email_dataset_cleaned.csv")
df['clean_text'] = df['clean_text'].fillna('').astype(str)
X = TfidfVectorizer().fit_transform(df['clean_text'])
y = df['label_str']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- Hyperparameter Tuning & Manual Logging ---
param_grid_nb = {'alpha': [0.1, 0.5, 1.0]}
param_grid_svm = {'C': [0.5, 1.0, 2.0]}

# Save parameter grids for artefact logging (Advance)
with open('param_grid_nb.json', 'w') as f:
	json.dump(param_grid_nb, f)
with open('param_grid_svm.json', 'w') as f:
	json.dump(param_grid_svm, f)

# --- Naive Bayes Tuning ---
for alpha in param_grid_nb['alpha']:
	with mlflow.start_run(run_name=f"NB_alpha_{alpha}"):
		model = MultinomialNB(alpha=alpha)
		model.fit(X_train, y_train)
		y_pred = model.predict(X_test)
		acc = accuracy_score(y_test, y_pred)
		report = classification_report(y_test, y_pred, output_dict=True)
		cm = confusion_matrix(y_test, y_pred)

		# Manual Logging
		mlflow.log_param("model", "MultinomialNB")
		mlflow.log_param("alpha", alpha)
		mlflow.log_metric("accuracy", acc)
		mlflow.log_metric("precision_spam", report['spam']['precision'])
		mlflow.log_metric("recall_spam", report['spam']['recall'])
		mlflow.log_metric("f1_spam", report['spam']['f1-score'])
		mlflow.log_metric("precision_ham", report['ham']['precision'])
		mlflow.log_metric("recall_ham", report['ham']['recall'])
		mlflow.log_metric("f1_ham", report['ham']['f1-score'])

		# Save & log confusion matrix
		plt.figure(figsize=(6,5))
		sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y_test.unique()), yticklabels=sorted(y_test.unique()))
		plt.title("Confusion Matrix - MultinomialNB")
		plt.ylabel('Label Asli')
		plt.xlabel('Label Prediksi')
		plt.tight_layout()
		cm_path = f"cm_nb_{alpha}.png"
		plt.savefig(cm_path)
		mlflow.log_artifact(cm_path)
		plt.close()

		# Save & log classification report
		report_path = f"report_nb_{alpha}.csv"
		pd.DataFrame(report).to_csv(report_path)
		mlflow.log_artifact(report_path)

		# Save & log model
		model_path = f"model_nb_{alpha}.pkl"
		joblib.dump(model, model_path)
		mlflow.log_artifact(model_path)

		# Log parameter grid (Advance artefact)
		mlflow.log_artifact('param_grid_nb.json')

		# Clean up
		os.remove(cm_path)
		os.remove(report_path)
		os.remove(model_path)

# --- SVM Tuning ---
for C in param_grid_svm['C']:
	with mlflow.start_run(run_name=f"SVM_C_{C}"):
		model = SVC(kernel='linear', C=C, probability=True)
		model.fit(X_train, y_train)
		y_pred = model.predict(X_test)
		acc = accuracy_score(y_test, y_pred)
		report = classification_report(y_test, y_pred, output_dict=True)
		cm = confusion_matrix(y_test, y_pred)

		# Manual Logging
		mlflow.log_param("model", "SVC")
		mlflow.log_param("C", C)
		mlflow.log_metric("accuracy", acc)
		mlflow.log_metric("precision_spam", report['spam']['precision'])
		mlflow.log_metric("recall_spam", report['spam']['recall'])
		mlflow.log_metric("f1_spam", report['spam']['f1-score'])
		mlflow.log_metric("precision_ham", report['ham']['precision'])
		mlflow.log_metric("recall_ham", report['ham']['recall'])
		mlflow.log_metric("f1_ham", report['ham']['f1-score'])

		# Save & log confusion matrix
		plt.figure(figsize=(6,5))
		sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y_test.unique()), yticklabels=sorted(y_test.unique()))
		plt.title("Confusion Matrix - SVM")
		plt.ylabel('Label Asli')
		plt.xlabel('Label Prediksi')
		plt.tight_layout()
		cm_path = f"cm_svm_{C}.png"
		plt.savefig(cm_path)
		mlflow.log_artifact(cm_path)
		plt.close()

		# Save & log classification report
		report_path = f"report_svm_{C}.csv"
		pd.DataFrame(report).to_csv(report_path)
		mlflow.log_artifact(report_path)

		# Save & log model
		model_path = f"model_svm_{C}.pkl"
		joblib.dump(model, model_path)
		mlflow.log_artifact(model_path)

		# Log parameter grid (Advance artefact)
		mlflow.log_artifact('param_grid_svm.json')

		# Clean up
		os.remove(cm_path)
		os.remove(report_path)
		os.remove(model_path)

print("Selesai! Cek hasil experiment di MLflow Tracking UI (local atau DagsHub).")