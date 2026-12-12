from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.feature_engineering import create_preprocessor


def train_model(X_train,y_train):
    preprocessor = create_preprocessor(X_train)
    model=RandomForestClassifier(n_estimators=100, random_state=42)
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipeline.fit(X_train, y_train)
    
    return pipeline