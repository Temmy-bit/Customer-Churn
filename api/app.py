import joblib
import pandas as pd
import pickle
# from flask import Flask, request, jsonify
from flask import Flask, request, jsonify,app,url_for,render_template
# from src.predict import load_and_predict

app = Flask(__name__)

# --- 1. Global Initialization ---
# Load assets once at startup to save memory and time
# try:
BUNDLE_PATH = "c:/Users/HP/Desktop/CustomerChurn/Customer-Churn/src/lgb_model.pkl"
ASSETS_PATH = "c:/Users/HP/Desktop/CustomerChurn/Customer-Churn/src/preprocessing_assets.pkl"

# bundle = joblib.load(BUNDLE_PATH)
# model = bundle["model"]
# features = bundle["features"]
# threshold = bundle["threshold"]

# with open(ASSETS_PATH, 'rb') as f:
#     saved_meta = pickle.load(f)

def load_and_predict(model_path, data_input):
    # 1. Load your model bundle and preprocessing assets
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    threshold = bundle["threshold"]
    
    with open(ASSETS_PATH, 'rb') as f:
        saved_meta = pickle.load(f)

    # 2. Define column names (Crucial: Must match your training data order)
    columns = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
        'tenure', 'PhoneService', 'MultipleLines', 'InternetService', 
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 
        'PaymentMethod', 'MonthlyCharges', 'TotalCharges'
    ]
    
    # 3. Convert input list to DataFrame
    test_df = pd.DataFrame(data_input, columns=columns)

    # 4. Apply High Value logic using the saved average
    # We use the column name directly now that it's a DataFrame
    test_df['is_high_value_customer'] = (test_df['TotalCharges'] > saved_meta['avg_total']).astype(int)
    # test_df['is_high_value_customer'] = 1

    # 5. Apply the saved LabelEncoders
    for col, le in saved_meta['encoders'].items():
        if col in test_df.columns:
            test_df[col] = le.transform(test_df[col])
    
    # 6. Final preprocessing (dummies and alignment)
    test = pd.get_dummies(test_df)
    test = test.reindex(columns=features, fill_value=0)
    # print(test_df.columns)
    
    # 7. Prediction
    probs = model.predict_proba(test)[:, 1]
    preds = (probs > threshold).astype(int)
    
    return probs, preds

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict_form', methods=['POST'])
def predict_form():
    try:
        form = request.form

        row = [[
            # 0000,
            form['gender'],
            int(form['SeniorCitizen']),
            form['Partner'],
            form['Dependents'],
            int(form['tenure']),
            form['PhoneService'],
            form['MultipleLines'],
            form['InternetService'],
            form['OnlineSecurity'],
            form['OnlineBackup'],
            form['DeviceProtection'],
            form['TechSupport'],
            form['StreamingTV'],
            form['StreamingMovies'],
            form['Contract'],
            form['PaperlessBilling'],
            form['PaymentMethod'],
            float(form['MonthlyCharges']),
            float(form['TotalCharges']),
            # 1 # is_high_value_customer
        ]]

        probs, preds = load_and_predict(BUNDLE_PATH,row)
        
        result = f"Churn Risk: {'High' if preds[0]==1 else 'Low'} | Probability: {probs[0]:.4f}"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        # with open(BUNDLE_PATH, 'rb') as f:
            # saved_meta = pickle.load(f)
        #     print(saved_meta['avg_total'])
        return str(e)

if __name__ == "__main__":
    # Run the app (debug=True for development only)
    app.run(debug=True)