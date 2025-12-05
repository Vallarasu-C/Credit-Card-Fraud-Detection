"""Run the main training & evaluation pipeline."""
from src.data_preprocessing import load_and_preprocess
from src.train_classifiers import run_classification
from src.train_regressors import run_regression




def main():
    # Adjust path if needed
    data_path = 'data/creditcard.csv'


    df = load_and_preprocess(data_path)


    # Classification (RF, SVM)
    run_classification(df)


    # Regression (XGBoost predict Amount)
    run_regression('data/creditcard.csv')




if __name__ == '__main__':
    main()