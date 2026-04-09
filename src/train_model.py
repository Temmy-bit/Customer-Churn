import pandas as pd
import joblib

from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from data_preprocessing import preprocess
from models import get_models


def train_and_save(train_df,test_df, model_name="rf"):
    
    X,y,test = preprocess(train_df,test_df)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Get model from models.py
    models = get_models()
    
    for model in models:
        # Train
        print(model)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_probs = model.predict_proba(X_test)[:, 1]
        y_pred = (y_probs > 0.5).astype(int)

        
        print(f"Model: {model.__class__.__name__()}")
        print("ROC-AUC:", roc_auc_score(y_test, y_probs))
        print(classification_report(y_test, y_pred))
        
        # Save model bundle
        joblib.dump({
            "model": model,
            "features": X.columns.tolist(),
            "threshold": 0.3,
            "model_name": model_name
        }, f"{model_name}_model.pkl")
        
        print("Model saved!")


if __name__ == "__main__":
    train_df = pd.read_csv("C:/Users/HP/Desktop/CustomerChurn/Customer-Churn/data/train.csv")
    test_df = pd.read_csv("C:/Users/HP/Desktop/CustomerChurn/Customer-Churn/data/test.csv")
    
    # Choose model: "rf", "lgb", "xgb"
    train_and_save(train_df,test_df, model_name="lgb")