from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

def get_models():
    
    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight={0:3, 1:7},
        random_state=42
    )
    
    lgb = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        class_weight={0:3, 1:7},
        random_state=42
    )
    
    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    return rf, lgb, xgb