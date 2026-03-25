import pandas as pd
from sklearn.preprocessing import LabelEncoder

def create_features(df):
    df = df.copy()
    
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    df['CLV'] = df['MonthlyCharges'] * df['tenure']
    df['avg_monthly_charges'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['price_sensitivity'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)
    
    service_cols = [
        'PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies'
    ]
    
    df['num_services'] = (df[service_cols] == 'Yes').sum(axis=1)

    avg_total = df['TotalCharges'].mean()

    df['is_high_value_customer'] = (df['TotalCharges'] > avg_total).astype(int)
    
    cat_cols = df.select_dtypes(include='object').columns

    for cols in cat_cols:
        df[cols] = LabelEncoder().fit_transform(df[cols])
        
    return df