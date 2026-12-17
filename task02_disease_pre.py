"""
Disease Prediction from Medical Data
=====================================
Objective: Predict disease based on patient data.
Approach: Classification with multiple ML algorithms.
Datasets: Heart Disease, Diabetes, Breast Cancer (UCI ML Repository).
Algorithms: Logistic Regression, SVM, Random Forest, XGBoost.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from urllib.request import urlretrieve
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, cross_val_score,
                                      StratifiedKFold, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, roc_curve, auc)
from sklearn.pipeline import Pipeline

try:
    xgboost = __import__('xgboost')
    XGBClassifier = getattr(xgboost, 'XGBClassifier')
    HAS_XGB = True
except (ImportError, AttributeError):
    XGBClassifier = None
    HAS_XGB = False

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================
class Config:
    DATA_DIR = "medical_data"
    OUTPUT_DIR = "medical_output"
    MODELS_DIR = "medical_models"
    
    # Dataset URLs
    HEART_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                 "heart-disease/processed.cleveland.data")
    DIABETES_URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/"
                    "master/pima-indians-diabetes.data.csv")
    
    HEART_COLUMNS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                     'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    DIABETES_COLUMNS = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                        'insulin', 'bmi', 'diabetes_pedigree', 'age', 'target']
    
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    CV_FOLDS = 5
    SHOW_PLOTS = False


# =============================================================================
# DATA LOADING
# =============================================================================
def load_heart_disease(config):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    path = os.path.join(config.DATA_DIR, "heart_disease.csv")
    if not os.path.exists(path):
        print(f"[INFO] Downloading heart disease dataset from UCI...")
        try:
            urlretrieve(config.HEART_URL, path)
        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            return None
    df = pd.read_csv(path, header=None, names=config.HEART_COLUMNS, na_values="?")
    # Binarize target (0 = healthy, 1 = disease)
    df['target'] = (df['target'] > 0).astype(int)
    return df


def load_diabetes(config):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    path = os.path.join(config.DATA_DIR, "diabetes.csv")
    if not os.path.exists(path):
        print(f"[INFO] Downloading diabetes dataset...")
        try:
            urlretrieve(config.DIABETES_URL, path)
        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            return None
    df = pd.read_csv(path, header=None, names=config.DIABETES_COLUMNS)
    return df


def load_breast_cancer_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df


# =============================================================================
# MODELS
# =============================================================================
def get_models(config):
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=2000, random_state=config.RANDOM_STATE),
        'SVM': SVC(kernel='rbf', probability=True, random_state=config.RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE),
    }
    if HAS_XGB:
        models['XGBoost'] = XGBClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE,
            eval_metric='logloss', use_label_encoder=False)
    else:
        models['Gradient Boosting'] = GradientBoostingClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE)
    return models


def create_pipeline(model):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', model),
    ])


# =============================================================================
# TRAINING & EVALUATION
# =============================================================================
def train_and_evaluate(df, dataset_name, config):
    X = df.drop('target', axis=1)
    y = df['target']
    feature_names = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y)
    
    print(f"\n[INFO] Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    models = get_models(config)
    results = {}
    
    for name, model in models.items():
        pipe = create_pipeline(model)
        pipe.fit(X_train, y_train)
        
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
        }
        
        # Cross-validation on full data
        cv_scores = cross_val_score(
            create_pipeline(model), X, y,
            cv=StratifiedKFold(config.CV_FOLDS, shuffle=True,
                               random_state=config.RANDOM_STATE),
            scoring='roc_auc')
        metrics['cv_roc_auc'] = cv_scores.mean()
        
        results[name] = {
            **metrics,
            'pipeline': pipe,
            'y_pred': y_pred,
            'y_prob': y_prob,
        }
    
    return results, X_train, X_test, y_train, y_test, feature_names


# =============================================================================
# VISUALIZATIONS
# =============================================================================
def plot_model_comparison(results, dataset_name, config):
    metrics_df = pd.DataFrame({
        name: {k: v for k, v in r.items()
               if k not in ['pipeline', 'y_pred', 'y_prob']}
        for name, r in results.items()
    }).T
    
    fig, ax = plt.subplots(figsize=(12, 6))
    metrics_df[['accuracy', 'precision', 'recall', 'f1', 'roc_auc']].plot(
        kind='bar', ax=ax)
    ax.set_title(f'Model Comparison - {dataset_name}')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR,
                f'{dataset_name.replace(" ", "_")}_model_comparison.png'), dpi=150)
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_roc_curves(results, y_test, dataset_name, config):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curves - {dataset_name}')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR,
                f'{dataset_name.replace(" ", "_")}_roc_curves.png'), dpi=150)
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_confusion_matrices(results, y_test, dataset_name, config):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Healthy', 'Disease'],
                    yticklabels=['Healthy', 'Disease'])
        ax.set_title(f'{name}\nAcc={r["accuracy"]:.3f}')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR,
                f'{dataset_name.replace(" ", "_")}_confusion_matrices.png'), dpi=150)
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_feature_importance(results, feature_names, dataset_name, config):
    # Try Random Forest first, then any tree model
    for key in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
        if key in results:
            clf = results[key]['pipeline'].named_steps['clf']
            if hasattr(clf, 'feature_importances_'):
                importances = pd.Series(
                    clf.feature_importances_, index=feature_names
                ).sort_values(ascending=True)
                
                fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names)*0.3)))
                importances.plot(kind='barh', ax=ax, color='steelblue')
                ax.set_title(f'Feature Importance ({key}) - {dataset_name}')
                ax.set_xlabel('Importance')
                plt.tight_layout()
                plt.savefig(os.path.join(config.OUTPUT_DIR,
                            f'{dataset_name.replace(" ", "_")}_feature_importance.png'),
                            dpi=150)
                if config.SHOW_PLOTS:
                    plt.show()
                plt.close()
                return


# =============================================================================
# PREDICTION ON NEW PATIENT
# =============================================================================
def predict_patient(pipe, patient_data, feature_names):
    df = pd.DataFrame([patient_data])[feature_names]
    pred = pipe.predict(df)[0]
    prob = pipe.predict_proba(df)[0]
    return int(pred), prob


def demo_prediction(results, X_test, y_test, feature_names, dataset_name):
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    best = results[best_name]
    pipe = best['pipeline']
    
    sample = X_test.iloc[[0]]
    actual = int(y_test.iloc[0])
    pred = int(pipe.predict(sample)[0])
    prob = pipe.predict_proba(sample)[0]
    
    print(f"\n  Demo Prediction ({dataset_name}, model={best_name}):")
    print(f"  Sample patient features:")
    for name, val in sample.iloc[0].items():
        print(f"    {name}: {val}")
    print(f"  Actual:    {'Disease' if actual == 1 else 'Healthy'}")
    print(f"  Predicted: {'Disease' if pred == 1 else 'Healthy'}")
    print(f"  Probability (disease): {prob[1]*100:.2f}%")


# =============================================================================
# MAIN
# =============================================================================
def main():
    config = Config()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    # Load datasets
    print("=" * 70)
    print("LOADING DATASETS")
    print("=" * 70)
    
    datasets = {}
    heart = load_heart_disease(config)
    if heart is not None:
        datasets['Heart Disease'] = heart
    diabetes = load_diabetes(config)
    if diabetes is not None:
        datasets['Diabetes'] = diabetes
    datasets['Breast Cancer'] = load_breast_cancer_data()
    
    # Process each dataset
    all_results = {}
    for ds_name, df in datasets.items():
        print("\n" + "=" * 70)
        print(f"DATASET: {ds_name}")
        print("=" * 70)
        print(f"Shape: {df.shape}")
        print(f"Features: {df.shape[1]-1}, Samples: {df.shape[0]}")
        print(f"Class distribution:\n{df['target'].value_counts().to_dict()}")
        print(f"Missing values: {df.isnull().sum().sum()}")
        
        results, X_train, X_test, y_train, y_test, feature_names = \
            train_and_evaluate(df, ds_name, config)
        
        # Print metrics table
        metrics_df = pd.DataFrame({
            name: {k: v for k, v in r.items()
                   if k not in ['pipeline', 'y_pred', 'y_prob']}
            for name, r in results.items()
        }).T
        print(f"\n[METRICS]\n{metrics_df.round(4)}")
        
        # Best model
        best_name = metrics_df['roc_auc'].idxmax()
        print(f"\n[BEST MODEL] {best_name} (ROC-AUC={metrics_df.loc[best_name, 'roc_auc']:.4f})")
        
        # Detailed report for best model
        print(f"\n[DETAILED REPORT - {best_name}]")
        print(classification_report(
            y_test, results[best_name]['y_pred'],
            target_names=['Healthy', 'Disease']))
        
        # Visualizations
        plot_model_comparison(results, ds_name, config)
        plot_roc_curves(results, y_test, ds_name, config)
        plot_confusion_matrices(results, y_test, ds_name, config)
        plot_feature_importance(results, feature_names, ds_name, config)
        
        # Demo prediction
        demo_prediction(results, X_test, y_test, feature_names, ds_name)
        
        # Save best model
        model_path = os.path.join(config.MODELS_DIR,
                                  f"{ds_name.replace(' ', '_')}_best_model.pkl")
        joblib.dump(results[best_name]['pipeline'], model_path)
        print(f"\n[INFO] Best model saved: {model_path}")
        
        all_results[ds_name] = {
            'best_model': best_name,
            'metrics': metrics_df,
            'feature_names': feature_names,
        }
    
    # Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for ds_name, info in all_results.items():
        best = info['best_model']
        auc = info['metrics'].loc[best, 'roc_auc']
        acc = info['metrics'].loc[best, 'accuracy']
        print(f"  {ds_name:<20} → {best:<20} "
              f"Accuracy={acc:.4f}  ROC-AUC={auc:.4f}")


if __name__ == "__main__":
    main()