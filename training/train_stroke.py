import pandas as pd
import joblib
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/stroke.csv").drop(columns=["id"])  
X, y = df.drop(columns=["stroke"]), df["stroke"]  
X_train, X_test, y_train, y_test = train_test_split(  
    X, y, test_size=0.2, random_state=42, stratify=y  
)

num_feats = X.select_dtypes("number").columns.tolist()  
cat_feats = X.select_dtypes(exclude="number").columns.tolist()  

preprocessor = ColumnTransformer(  
    transformers=[  
        ("num", SimpleImputer(strategy="mean"), num_feats),  
        ("cat", Pipeline([  
            ("imp", SimpleImputer(strategy="most_frequent")),  
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))  
        ]), cat_feats),  
    ]  
)

base_clf = XGBClassifier(  
    n_estimators=200,  
    scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),  
    use_label_encoder=False,  
    eval_metric="logloss",  
    random_state=42  
)

calibrated_clf = CalibratedClassifierCV(  
    base_clf,  
    method="isotonic",  
    cv=5  
)

pipeline = Pipeline([  
    ("prep",  preprocessor),  
    ("smote", SMOTE(random_state=42)),  
    ("clf",   calibrated_clf)  
])

pipeline.fit(X_train, y_train)  

y_pred  = pipeline.predict(X_test)  
y_proba = pipeline.predict_proba(X_test)[:, 1]  

from sklearn.metrics import accuracy_score, roc_auc_score  
print("Stroke accuracy:", accuracy_score(y_test, y_pred))  
print("Stroke AUC:     ", roc_auc_score(y_test, y_proba))  
joblib.dump(pipeline, "models_saved/stroke_model.pkl")  
