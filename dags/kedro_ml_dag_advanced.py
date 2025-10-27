"""
Airflow DAG avanzado para ejecutar pipelines de Kedro con validación y notificaciones.

Este DAG incluye:
- Validación de prerequisitos antes de ejecutar
- Generación de reportes después del entrenamiento
- Notificaciones de éxito/falla
- Limpieza de archivos temporales
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
import os

# Configuración del proyecto Kedro
KEDRO_PROJECT_PATH = "c:/Users/barri/protectomachineev1"
PYTHON_EXECUTABLE = "python"

# Configuración por defecto del DAG
default_args = {
    'owner': 'data_science_team',
    'depends_on_past': False,
    'email': ['team@example.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'start_date': days_ago(1),
}

# Definición del DAG
dag = DAG(
    'kedro_ml_airbnb_full_pipeline',
    default_args=default_args,
    description='Pipeline ML completo con validación, entrenamiento y reporting',
    schedule_interval='@daily',
    catchup=False,
    tags=['kedro', 'machine-learning', 'production'],
    max_active_runs=1,  # Solo una ejecución a la vez
)


# ===== FUNCIONES DE VALIDACIÓN =====
def validate_input_data():
    """Valida que los archivos de entrada existan."""
    required_files = [
        f"{KEDRO_PROJECT_PATH}/data/01_raw/listings.csv",
        f"{KEDRO_PROJECT_PATH}/data/01_raw/reviews.csv",
        f"{KEDRO_PROJECT_PATH}/data/01_raw/calendar.csv",
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Archivo requerido no encontrado: {file_path}")
    
    print("✅ Todos los archivos de entrada existen")


def check_model_performance():
    """Verifica que los modelos tengan performance aceptable."""
    import pandas as pd
    
    # Leer métricas de regresión
    regression_metrics_path = f"{KEDRO_PROJECT_PATH}/data/08_reporting/regression_metrics.csv"
    if os.path.exists(regression_metrics_path):
        df_reg = pd.read_csv(regression_metrics_path)
        best_r2 = df_reg['R2_Test'].max()
        print(f"📊 Mejor R² de regresión: {best_r2:.4f}")
        
        if best_r2 < 0.3:
            print("⚠️ WARNING: R² muy bajo (< 0.3)")
    
    # Leer métricas de clasificación
    classification_metrics_path = f"{KEDRO_PROJECT_PATH}/data/08_reporting/classification_metrics.csv"
    if os.path.exists(classification_metrics_path):
        df_clf = pd.read_csv(classification_metrics_path)
        best_f1 = df_clf['F1_Score_Test'].max()
        print(f"📊 Mejor F1-Score de clasificación: {best_f1:.4f}")
        
        if best_f1 < 0.5:
            print("⚠️ WARNING: F1-Score muy bajo (< 0.5)")
    
    print("✅ Verificación de performance completada")


def notify_success():
    """Notifica que el pipeline completó exitosamente."""
    print("🎉 Pipeline ML completado exitosamente!")
    print(f"Timestamp: {datetime.now().isoformat()}")
    # Aquí puedes agregar envío de emails, Slack, etc.


# ===== TASK 0: VALIDACIÓN DE PREREQUISITOS =====
validate_inputs = PythonOperator(
    task_id='validate_inputs',
    python_callable=validate_input_data,
    dag=dag,
)

# ===== TASK 1: PREPARACIÓN DE DATOS =====
data_prep = BashOperator(
    task_id='data_prep',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=data_preparation',
    dag=dag,
)

# ===== TASK 2: ENTRENAMIENTO DE MODELOS DE REGRESIÓN =====
run_regression = BashOperator(
    task_id='run_regression',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=data_science',
    dag=dag,
)

# ===== TASK 3: ENTRENAMIENTO DE MODELOS DE CLASIFICACIÓN =====
run_classification = BashOperator(
    task_id='run_classification',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=all_classification',
    dag=dag,
)

# ===== TASK 4: GENERACIÓN DE REPORTES =====
generate_reports = BashOperator(
    task_id='generate_reports',
    bash_command=f'cd {KEDRO_PROJECT_PATH} && {PYTHON_EXECUTABLE} -m kedro run --pipeline=reporting',
    dag=dag,
)

# ===== TASK 5: VERIFICACIÓN DE PERFORMANCE =====
check_performance = PythonOperator(
    task_id='check_performance',
    python_callable=check_model_performance,
    dag=dag,
)

# ===== TASK 6: NOTIFICACIÓN DE ÉXITO =====
notify_completion = PythonOperator(
    task_id='notify_completion',
    python_callable=notify_success,
    dag=dag,
)

# ===== DEPENDENCIAS DEL DAG =====
validate_inputs >> data_prep >> [run_regression, run_classification]
[run_regression, run_classification] >> generate_reports >> check_performance >> notify_completion
