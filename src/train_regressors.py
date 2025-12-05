import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


def run_regression(path: str):
    df = pd.read_csv(path)
    X = df.drop(['Amount', 'Class', 'Time'], axis=1)
    y = df['Amount']


    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)


    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1, verbosity=0)
    xgb.fit(X_tr, y_tr)


    y_pred = xgb.predict(X_te)
    print('MAE:', mean_absolute_error(y_te, y_pred))
    print('RMSE:', mean_squared_error(y_te, y_pred, squared=False))
    print('R2:', r2_score(y_te, y_pred))


    joblib.dump(xgb, 'models/xgb_regressor.joblib')