import numpy as np
import pandas as pd
from features import create_features



def preprocess(train_df, test_df):
    
    X = create_features(train_df.drop('Churn', axis=1))
    y = train_df['Churn'].map({'No': 0, 'Yes': 1})
    
    test = create_features(test_df)
    
    # X = pd.get_dummies(X)
    # test = pd.get_dummies(test)
    
    X, test = X.align(test, join='left', axis=1, fill_value=0)
    
    return X, y, test