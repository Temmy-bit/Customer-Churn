import pandas as pd
from train_model import train_and_save
from predict import load_and_predict


def run_all():
    
    # Load data
    train_df = pd.read_csv("C:/Users/HP/Desktop/CustomerChurn/Customer-Churn/data/train.csv")
    test_df = pd.read_csv("C:/Users/HP/Desktop/CustomerChurn/Customer-Churn/data/test.csv")
    
    # Train
    train_and_save(train_df,test_df, model_name="lgb")
    
    # Predict
    probs, preds = load_and_predict("lgb_model.pkl",test_df)
    
    # Save submission
    submission = pd.DataFrame({
        "id": test_df["id"],
        "Churn": preds
    })
    
    submission.to_csv("submission.csv", index=False)
    print(submission.shape)
    
    print("Pipeline complete 🚀")


if __name__ == "__main__":
    run_all()