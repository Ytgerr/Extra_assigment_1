import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DIR = os.path.join(ROOT, 'data', 'raw')
PROC_DIR = os.path.join(ROOT, 'data', 'processed')
ENCODER_DIR = os.path.join(ROOT, 'models')

os.makedirs(PROC_DIR, exist_ok=True)

INPUT_CSV = os.path.join(RAW_DIR, 'loan_data.csv') 
TRAIN_OUT = os.path.join(PROC_DIR, 'train.csv')
TEST_OUT = os.path.join(PROC_DIR, 'test.csv')
ENCODER_OUT = os.path.join(ENCODER_DIR, 'ohe_encoder.pkl')

data = pd.read_csv(INPUT_CSV)

categorical_cols = ["person_gender","person_education","person_home_ownership",
                    "loan_intent","previous_loan_defaults_on_file"]
numeric_cols = [c for c in data.columns if c not in categorical_cols]

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_cats = encoder.fit_transform(data[categorical_cols])

encoded_col_names = encoder.get_feature_names_out(categorical_cols)

df_encoded = pd.DataFrame(encoded_cats, columns=encoded_col_names, index=data.index)
df_final = pd.concat([data[numeric_cols], df_encoded], axis=1)

df_final.fillna(method='ffill', inplace=True)

train, test = train_test_split(df_final, test_size=0.05, random_state=42)

train.to_csv(TRAIN_OUT, index=False)
test.to_csv(TEST_OUT, index=False)
joblib.dump(encoder, ENCODER_OUT)
