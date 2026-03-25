from sklearn.metrics import roc_auc_score, confusion_matrix,classification_report,f1_score,precision_score,recall_score

def evaluate_model(model, X, y, threshold=0.5):
    
    # Probabilities
    y_probs = model.predict_proba(X)[:, 1]
    
    # Convert to class
    y_pred = (y_probs > threshold).astype(int)
    
    # Metrics
    roc = roc_auc_score(y, y_probs)
    
    print("ROC-AUC:", roc)
    print("\nClassification Report:")
    print(classification_report(y, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y, y_pred))
    
    return {
        "roc_auc": roc,
        "y_probs": y_probs,
        "y_pred": y_pred
    }