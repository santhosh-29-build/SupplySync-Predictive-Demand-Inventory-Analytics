import pandas as pd 
from src.data.data_loader import load_data


def explore_data():

    df = load_data()


    print("\nDUPLICATE RECORDS")
    print(df.duplicated().sum())


    print("\nCATEGORICAL FEATURES")

    categorical_cols = df.select_dtypes(
        include="object"
    ).columns

    for col in categorical_cols:
        print(f"\n{col}:")
        print(df[col].nunique())
        print(df[col].unique())

 
    print("\nDISRUPTION DISTRIBUTION")
    print(df["Disruption_Occurred"].value_counts())

    print("\nDISRUPTION PERCENTAGE")
    print(
        df["Disruption_Occurred"]
        .value_counts(normalize=True) * 100
    )

    df["Date"] = pd.to_datetime(df["Date"])

    print("\nDATE RANGE")
    print("Start:", df["Date"].min())
    print("End:", df["Date"].max())


    print("\n NUMERICAL CORRELATION")
    print(
        df.select_dtypes(include="number").corr()
    )


if __name__ == "__main__":
    explore_data()
