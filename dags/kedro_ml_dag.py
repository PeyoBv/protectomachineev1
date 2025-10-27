"""
Airflow DAG para ejecutar pipelines de Kedro del proyecto Machine Learning Airbnb Seattle.

Este DAG orquesta la ejecución de:
1. Preparación de datos (data_engineering + data_processing)
2. Entrenamiento de modelos de regresión (5 modelos con GridSearchCV)
3. Entrenamiento de modelos de clasificación (5 modelos con GridSearchCV)

Los modelos de regresión y clasificación se ejecutan en paralelo después de la preparación.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago

# Configuración del proyecto Kedro
KEDRO_PROJECT_PATH = "c:/Users/barri/protectomachineev1"
PYTHON_EXECUTABLE = "python"  # O la ruta completa si usas un venv específico

# Configuración por defecto del DAG
default_args = {
    'owner': 'data_science_team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'start_date': days_ago(1),
}

# Definición del DAG
dag = DAG(
    'kedro_ml_airbnb_pipeline',
    default_args=default_args,
    description='Pipeline ML completo: preparación de datos, regresión y clasificación',
    schedule_interval='@daily',  # Ejecutar diariamente
    catchup=False,
    tags=['kedro', 'machine-learning', 'airbnb', 'regression', 'classification'],
)

# ===== TASK 1: PREPARACIÓN DE DATOS =====
data_prep = BashOperator(
    task_id='data_prep',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=data_preparation',
    dag=dag,
    doc_md="""
    ## Preparación de Datos
    
    Ejecuta los pipelines:
    - **data_engineering**: Validación y limpieza inicial de datos raw
    - **data_processing**: Feature engineering y transformaciones
    
    **Inputs:**
    - data/01_raw/listings.csv
    - data/01_raw/reviews.csv
    - data/01_raw/calendar.csv
    
    **Outputs:**
    - data/02_intermediate/listings_cleaned.parquet
    - data/02_intermediate/reviews_processed.parquet
    - data/03_primary/model_input_table.parquet
    
    **Duración estimada:** 30-60 segundos
    """,
)

# ===== TASK 2: ENTRENAMIENTO DE MODELOS DE REGRESIÓN =====
run_regression = BashOperator(
    task_id='run_regression',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=data_science',
    dag=dag,
    doc_md="""
    ## Entrenamiento de Modelos de Regresión
    
    Entrena 5 modelos para predecir precio de alojamientos:
    1. **LinearRegression** (baseline)
    2. **Ridge** con GridSearchCV (alphas: [0.1, 1.0, 10.0])
    3. **Lasso** con GridSearchCV (alphas: [0.01, 0.1, 1.0])
    4. **DecisionTreeRegressor** con GridSearchCV (max_depth: [5, 10, 15])
    5. **RandomForestRegressor** con GridSearchCV (n_estimators: [100, 150], max_depth: [5, 10])
    
    **Inputs:**
    - data/03_primary/model_input_table.parquet
    - conf/base/parameters_data_science.yml
    
    **Outputs:**
    - data/06_models/trained_models_dict.pickle
    - data/08_reporting/regression_metrics.csv
    
    **Métricas:**
    - R² Score
    - MAE (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - MAPE (Mean Absolute Percentage Error)
    
    **Duración estimada:** 10-15 segundos
    """,
)

# ===== TASK 3: ENTRENAMIENTO DE MODELOS DE CLASIFICACIÓN =====
run_classification = BashOperator(
    task_id='run_classification',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=all_classification',
    dag=dag,
    doc_md="""
    ## Entrenamiento de Modelos de Clasificación
    
    Entrena 5 modelos para predecir si un host es superhost:
    1. **LogisticRegression** con GridSearchCV (C: [0.1, 1.0, 10.0])
    2. **SVC** con GridSearchCV (C: [0.1, 1.0], kernel: ['linear', 'rbf'])
    3. **KNeighborsClassifier** con GridSearchCV (n_neighbors: [3, 5, 7])
    4. **DecisionTreeClassifier** con GridSearchCV (max_depth: [5, 10, 15])
    5. **RandomForestClassifier** con GridSearchCV (n_estimators: [100, 150], max_depth: [5, 10])
    
    **Inputs:**
    - data/03_primary/model_input_table.parquet
    - conf/base/parameters_data_science.yml
    
    **Outputs:**
    - data/06_models/trained_classification_models_dict.pickle
    - data/08_reporting/classification_metrics.csv
    - data/08_reporting/best_model_confusion_matrix.csv
    
    **Métricas:**
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    - AUC-ROC
    
    **Duración estimada:** 80-90 segundos
    """,
)

# ===== DEPENDENCIAS DEL DAG =====
# data_prep debe completarse antes de ejecutar los entrenamientos
# Los entrenamientos de regresión y clasificación se ejecutan en paralelo
data_prep >> [run_regression, run_classification]
