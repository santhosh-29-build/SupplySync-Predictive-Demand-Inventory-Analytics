
from src.data.data_loader import load_data
from src.preprocessing.cleaning import clean_data
from src.preprocessing.feature_engineering import (split_features_target,split_dataset,create_preprocessor)
from src.models.train import train_model
from sklearn.metrics import accuracy_score,classification_report
import pandas as pd

if __name__ == "__main__":

    df = load_data()

    cleaned_df = clean_data(df)

    X, y = split_features_target(cleaned_df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)
    
    trained_model=train_model(X_train, y_train)
    print("\nModel training completed successfully.")
    
    y_pred = trained_model.predict(X_test)
    print("\nPredictions on the test set:")
    print(y_pred[:10])
    
    comparsion=pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
    print("\nComparison of actual and predicted values:")
    print(comparsion.head(10))
    
    accuracy=accuracy_score(y_test, y_pred)
    print("\nAccuracy of the model",accuracy*100,"%")
    
    print("\n Classification report")
    print(classification_report(y_test, y_pred))    
    