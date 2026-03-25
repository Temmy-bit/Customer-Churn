def load_and_predict(model_path, test_df):
    
    import joblib
    import pandas as pd
    
    bundle = joblib.load(model_path)
    
    model = bundle["model"]
    features = bundle["features"]
    threshold = bundle["threshold"]
    
    test = pd.get_dummies(test_df)
    test = test.reindex(columns=features, fill_value=0)
    
    probs = model.predict_proba(test)[:, 1]
    preds = (probs > threshold).astype(int)
    
    return probs, preds