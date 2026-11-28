from sklearn.ensemble import RandomForestClassifier
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

def get_random_forest_model():
    """
    Returns configured Random Forest classifier.
    """
    return RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )

def get_xgboost_model(y_train):
    """
    Returns configured XGBoost classifier.
    Computes scale_pos_weight as ratio of negative to positive samples.
    """
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    
    # Calculate scale_pos_weight to address extreme class imbalance
    if num_pos > 0:
        scale_pos_weight = float(num_neg) / float(num_pos)
    else:
        scale_pos_weight = 1.0
        
    return XGBClassifier(
        n_estimators=200,
        scale_pos_weight=scale_pos_weight,
        verbosity=0,
        random_state=42,
        eval_metric='logloss'
    )
