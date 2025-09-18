import os
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DIR = os.path.join(ROOT, 'data', 'raw')
PROC_DIR = os.path.join(ROOT, 'data', 'processed')

os.makedirs(PROC_DIR, exist_ok=True)

INPUT_CSV = os.path.join(RAW_DIR, 'loan_data.csv') 
TRAIN_OUT = os.path.join(PROC_DIR, 'train.csv')
TEST_OUT = os.path.join(PROC_DIR, 'test.csv')

data = pd.read_csv(INPUT_CSV)

df=pd.get_dummies(data,columns=["person_gender","person_education",
                              "person_home_ownership","loan_intent",
                              "previous_loan_defaults_on_file"])

data.fillna(method='ffill', inplace=True)

train, test = train_test_split(data, test_size=0.2, random_state=42)

train.to_csv(TRAIN_OUT, index=False)
test.to_csv(TEST_OUT, index=False)