
from src.data.data_loader import load_data
from src.preprocessing.cleaning import clean_data
from src.preprocessing.feature_engineering import (split_features_target,split_dataset)

if __name__ == "__main__":

    df = load_data()

    cleaned_df = clean_data(df)

    X, y = split_features_target(cleaned_df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())