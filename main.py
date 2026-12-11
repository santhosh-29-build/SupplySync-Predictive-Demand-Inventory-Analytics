
from src.data.data_loader import load_data
from src.preprocessing.cleaning import clean_data
from src.preprocessing.cleaning import clean_data
from src.preprocessing.feature_engineering import split_features_target

df = load_data()

cleaned_df = clean_data(df)

X, y = split_features_target(cleaned_df)

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())