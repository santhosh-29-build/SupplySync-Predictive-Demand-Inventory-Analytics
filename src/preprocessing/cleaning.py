import pandas as pd

def clean_data(df):
    df=df.copy()
    
    
    df["Date"] = pd.to_datetime(df["Date"])
    
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    
    df = df.drop(columns=["Shipment_ID"])
    
    df = df.drop(columns=["Date"])
    
    return df
