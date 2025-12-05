import pandas as pd
from sklearn.preprocessing import StandardScaler




def load_and_preprocess(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)


# scaled columns
    scaler = StandardScaler()
    df['Scaled_Time'] = scaler.fit_transform(df[['Time']])
    df['Scaled_Amount'] = scaler.fit_transform(df[['Amount']])


# drop originals
    df = df.drop(['Time', 'Amount'], axis=1)
    return df