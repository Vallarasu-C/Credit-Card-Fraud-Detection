import numpy as np 
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib

def run_classification(df: pd.DataFrame):
    X = df.drop('Class', axis=1)
    y = df['Class']


    rus = RandomUnderSampler(random_state=42)
    X_res, y_res = rus.fit_resample(X, y)


    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42, stratify=y_res)


    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)


# Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    y_pred = rf.predict(X_test_s)


    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    print('RF metrics:', metrics)


    joblib.dump(rf, 'models/rf_classifier.joblib')
    joblib.dump(scaler, 'models/scaler_classification.joblib')


# SVM (as example)
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train_s, y_train)
    y_pred_svm = svm.predict(X_test_s)
    print('SVM acc:', accuracy_score(y_test, y_pred_svm))
    joblib.dump(svm, 'models/svm_classifier.joblib')