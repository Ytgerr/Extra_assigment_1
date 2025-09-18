from datetime import datetime,  timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
import os

PYTHON = "python3"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG( 
    dag_id = 'data_pipeline',
    default_args=default_args,
    schedule_interval = "*/5 * * * *",
    start_date = datetime(2025, 1, 1),
    catchup = False,
    max_active_runs = 1,
) as dag:
    data_engineering = BashOperator(
        task_id='data_engineering',
        bash_command=f'{PYTHON} {os.path.join(REPO_ROOT, "code", "datasets", "data_process.py")}'
    )

    model_train = BashOperator(
        task_id='model_train',
        bash_command=f'{PYTHON} {os.path.join(REPO_ROOT, "code", "models", "train.py")}'
    )

    deploy = BashOperator(
        task_id='deploy',
        bash_command=f'cd {os.path.join(REPO_ROOT, "code", "deployment")} && docker-compose up --build -d'
    )

    data_engineering >> model_train >> deploy