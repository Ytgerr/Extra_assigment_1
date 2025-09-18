import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import joblib
import mlflow.sklearn
from mlflow.models import infer_signature

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROC_DIR = os.path.join(ROOT, 'data', 'processed')
TRAIN_PATH = os.path.join(PROC_DIR, 'train.csv')
TEST_PATH = os.path.join(PROC_DIR, 'test.csv')
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)


X_train = train.drop(columns=['loan_status'])
y_train = train['loan_status']
X_test = test.drop(columns=['loan_status'])
y_test = test['loan_status']

X_train = X_train.astype("float64")
X_test = X_test.astype("float64")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:" + os.path.join(ROOT, "mlruns")))
experiment_name = "Loan_RF_Experiment"

try:
    experiment_id = mlflow.create_experiment(experiment_name)
except mlflow.exceptions.MlflowException:
    experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id

mlflow.sklearn.autolog()

params = {"n_estimators": 100, "random_state": 42}
with mlflow.start_run(run_name="Loan_RF_Run", experiment_id=experiment_id) as run:
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    signature = infer_signature(X_test, y_test)
    
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="loan_rf_model",
        signature=signature,
        input_example=X_test.iloc[:5],
        registered_model_name="Loan_RF_Model",
        pyfunc_predict_fn="predict"
    )
    
    local_model_path = os.path.join(MODELS_DIR, "loan_rf_model.pkl")
    joblib.dump(model, local_model_path)
    loaded_model = mlflow.sklearn.load_model(model_info.model_uri)
    preds = loaded_model.predict(X_test)
    
    eval_data = X_test.copy()
    eval_data["label"] = y_test
    if len(eval_data) > 500:
        eval_data_sample = eval_data.sample(n=500, random_state=42)
    else:
        eval_data_sample = eval_data
        
    results = mlflow.evaluate(
        model_info.model_uri,
        data=eval_data_sample,
        model_type="classifier",
        targets="label",
        evaluators=["default"],
    
    )
    
    print(f"Evaluation metrics:\n{results.metrics}")
