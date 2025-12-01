#!/usr/bin/env python3
"""
Enhanced Machine Learning Workflow for Synthetic Maternal Health Data

This script performs a complete ML workflow on the synthetic dataset:
1.  Data Preprocessing: Cleans, imputes, and transforms the data.
2.  Model Training: Trains multiple classifiers (Logistic Regression, Random Forest, XGBoost, LightGBM).
3.  Model Evaluation: Compares models and identifies the best performer.
4.  Save Artifacts: Saves the best model pipeline and evaluation plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pickle
import warnings

warnings.filterwarnings('ignore')

def run_workflow(data_path='maternal_health_synthetic.csv'):
    """Main function to run the entire ML workflow."""
    
    print("Starting enhanced ML workflow...")
    
    # Load data
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Dataset loaded successfully: {df.shape}")
    except FileNotFoundError:
        print(f"✗ Error: Dataset not found at {data_path}")
        return

    # Define features and target
    X = df.drop(['RiskLevel', 'PatientID', 'Complications'], axis=1)
    y = df['RiskLevel']

    # Encode target variable
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    target_names = le.classes_
    print(f"✓ Target variable encoded. Classes: {target_names}")

    # Identify feature types
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Create preprocessing pipelines
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    # Create the main preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    # Define models to evaluate
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss'),
        "LightGBM": LGBMClassifier(random_state=42)
    }

    results = {}
    best_model = None
    best_accuracy = 0

    print("\n--- Training and Evaluating Models ---")
    for name, model in models.items():
        # Create full pipeline
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                 ('classifier', model)])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
        
        print(f"\n--- {name} ---")
        print(f"Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        # Check for best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = pipeline
            best_model_name = name

    print(f"\n🏆 Best Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")

    # --- Save Artifacts ---
    # Save the best model pipeline
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print("✓ Best model pipeline saved to best_model.pkl")

    # Save the label encoder
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    print("✓ Label encoder saved to label_encoder.pkl")

    # Plot and save model comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(results.keys()), y=list(results.values()))
    plt.title("Model Performance Comparison")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    print("✓ Model comparison plot saved.")

    # Plot and save confusion matrix for the best model
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix for {best_model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("✓ Confusion matrix for best model saved.")
    
    print("\nWorkflow finished successfully.")

if __name__ == "__main__":
    run_workflow()

