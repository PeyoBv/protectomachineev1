import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    r2_score, 
    accuracy_score,
    classification_report,
    confusion_matrix
)
import pickle

logger = logging.getLogger(__name__)


def prepare_features(data: pd.DataFrame, parameters: Dict[str, Any]) -> pd.DataFrame:
    """
    Prepara features para machine learning incluyendo encoding de categóricas.
    
    Args:
        data: DataFrame con datos procesados
        parameters: Parámetros de configuración
        
    Returns:
        DataFrame con features preparadas
    """
    logger.info(f"Preparando features para {len(data)} registros")
    
    # Filtrar por precio si está definido
    if 'price_limits' in parameters:
        min_price = parameters['price_limits']['min_price']
        max_price = parameters['price_limits']['max_price']
        target_col = parameters.get('target_column', 'price_cleaned')
        
        if target_col in data.columns:
            initial_size = len(data)
            data = data[
                (data[target_col] >= min_price) & 
                (data[target_col] <= max_price)
            ]
            logger.info(f"Filtrado por precio: {initial_size} -> {len(data)} registros")
    
    # Crear DataFrame de features
    feature_data = data.copy()
    
    # Procesar features categóricas con Label Encoding
    categorical_features = parameters.get('categorical_features', [])
    for cat_feature in categorical_features:
        if cat_feature in feature_data.columns:
            # Convertir todo a string primero para evitar errores de tipo mixto
            feature_data[cat_feature] = feature_data[cat_feature].astype(str).fillna('Unknown')
            
            # Label encoding
            le = LabelEncoder()
            feature_data[f'{cat_feature}_encoded'] = le.fit_transform(feature_data[cat_feature])
            logger.info(f"Encoded {cat_feature}: {len(le.classes_)} unique values")
    
    # Rellenar NaN en features numéricas
    numeric_features = parameters.get('numeric_features', [])
    for num_feature in numeric_features:
        if num_feature in feature_data.columns:
            # Rellenar con mediana
            median_val = feature_data[num_feature].median()
            feature_data[num_feature] = feature_data[num_feature].fillna(median_val)
    
    logger.info(f"Features preparadas. Shape: {feature_data.shape}")
    return feature_data


def split_data(data: pd.DataFrame, parameters: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide datos en conjuntos de entrenamiento y prueba.
    
    Args:
        data: DataFrame con features preparadas
        parameters: Parámetros de configuración
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info("Dividiendo datos en train/test")
    
    # Obtener target
    target_column = parameters.get('target_column', 'price_cleaned')
    
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' no encontrada en los datos")
    
    # Construir lista de features finales
    all_features = []
    
    # Features numéricas
    numeric_features = parameters.get('numeric_features', [])
    for feature in numeric_features:
        if feature in data.columns:
            all_features.append(feature)
    
    # Features categóricas encodadas
    categorical_features = parameters.get('categorical_features', [])
    for feature in categorical_features:
        encoded_feature = f'{feature}_encoded'
        if encoded_feature in data.columns:
            all_features.append(encoded_feature)
    
    logger.info(f"Features seleccionadas: {all_features}")
    
    # Preparar X e y
    X = data[all_features]
    y = data[target_column]
    
    # Split
    test_size = parameters.get('test_size', 0.2)
    random_state = parameters.get('random_state', 42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    logger.info(f"Datos divididos: Train {X_train.shape[0]}, Test {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def train_regression_models(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    parameters: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Entrena múltiples modelos de regresión con y sin GridSearchCV.
    
    Se entrenan 5 modelos:
    1. LinearRegression (sin GridSearch)
    2. Ridge con GridSearch (alpha)
    3. Lasso con GridSearch (alpha)
    4. DecisionTreeRegressor con GridSearch (max_depth)
    5. RandomForestRegressor con GridSearch (n_estimators, max_depth)
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento  
        parameters: Parámetros de configuración
        
    Returns:
        Diccionario con los 5 modelos entrenados y sus métricas
    """
    logger.info("=" * 70)
    logger.info("ENTRENANDO MÚLTIPLES MODELOS DE REGRESIÓN")
    logger.info("=" * 70)
    
    # Configuración de GridSearchCV
    cv_folds = parameters.get('cv_folds', 5)
    scoring = parameters.get('scoring', 'r2')
    random_state = parameters.get('random_state', 42)
    
    # Diccionario para almacenar todos los modelos
    trained_models = {}
    
    # ========== 1. LINEAR REGRESSION (Sin GridSearch) ==========
    logger.info("\n[1/5] Entrenando LinearRegression (sin GridSearch)...")
    try:
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        
        # Evaluar en train
        train_score = lr_model.score(X_train, y_train)
        
        trained_models['LinearRegression'] = {
            'model': lr_model,
            'train_r2': train_score,
            'best_params': None,
            'grid_search': False
        }
        
        logger.info(f"✓ LinearRegression entrenado")
        logger.info(f"  Train R²: {train_score:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando LinearRegression: {e}")
        trained_models['LinearRegression'] = None
    
    # ========== 2. RIDGE (Con GridSearch) ==========
    logger.info("\n[2/5] Entrenando Ridge con GridSearchCV...")
    try:
        ridge_params = {
            'alpha': parameters.get('ridge_alphas', [0.1, 1.0, 10.0])
        }
        
        ridge_model = Ridge(random_state=random_state)
        ridge_grid = GridSearchCV(
            ridge_model,
            param_grid=ridge_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        ridge_grid.fit(X_train, y_train)
        
        trained_models['Ridge'] = {
            'model': ridge_grid.best_estimator_,
            'train_r2': ridge_grid.best_score_,
            'best_params': ridge_grid.best_params_,
            'grid_search': True,
            'cv_results': ridge_grid.cv_results_
        }
        
        logger.info(f"✓ Ridge entrenado con GridSearchCV")
        logger.info(f"  Mejor alpha: {ridge_grid.best_params_['alpha']}")
        logger.info(f"  Mejor CV R²: {ridge_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando Ridge: {e}")
        trained_models['Ridge'] = None
    
    # ========== 3. LASSO (Con GridSearch) ==========
    logger.info("\n[3/5] Entrenando Lasso con GridSearchCV...")
    try:
        lasso_params = {
            'alpha': parameters.get('lasso_alphas', [0.01, 0.1, 1.0])
        }
        
        lasso_model = Lasso(random_state=random_state, max_iter=10000)
        lasso_grid = GridSearchCV(
            lasso_model,
            param_grid=lasso_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        lasso_grid.fit(X_train, y_train)
        
        trained_models['Lasso'] = {
            'model': lasso_grid.best_estimator_,
            'train_r2': lasso_grid.best_score_,
            'best_params': lasso_grid.best_params_,
            'grid_search': True,
            'cv_results': lasso_grid.cv_results_
        }
        
        logger.info(f"✓ Lasso entrenado con GridSearchCV")
        logger.info(f"  Mejor alpha: {lasso_grid.best_params_['alpha']}")
        logger.info(f"  Mejor CV R²: {lasso_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando Lasso: {e}")
        trained_models['Lasso'] = None
    
    # ========== 4. DECISION TREE REGRESSOR (Con GridSearch) ==========
    logger.info("\n[4/5] Entrenando DecisionTreeRegressor con GridSearchCV...")
    try:
        dt_params = {
            'max_depth': parameters.get('dt_max_depths', [5, 10, 15])
        }
        
        dt_model = DecisionTreeRegressor(random_state=random_state)
        dt_grid = GridSearchCV(
            dt_model,
            param_grid=dt_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        dt_grid.fit(X_train, y_train)
        
        trained_models['DecisionTreeRegressor'] = {
            'model': dt_grid.best_estimator_,
            'train_r2': dt_grid.best_score_,
            'best_params': dt_grid.best_params_,
            'grid_search': True,
            'cv_results': dt_grid.cv_results_
        }
        
        logger.info(f"✓ DecisionTreeRegressor entrenado con GridSearchCV")
        logger.info(f"  Mejor max_depth: {dt_grid.best_params_['max_depth']}")
        logger.info(f"  Mejor CV R²: {dt_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando DecisionTreeRegressor: {e}")
        trained_models['DecisionTreeRegressor'] = None
    
    # ========== 5. RANDOM FOREST REGRESSOR (Con GridSearch) ==========
    logger.info("\n[5/5] Entrenando RandomForestRegressor con GridSearchCV...")
    try:
        rf_params = {
            'n_estimators': parameters.get('rf_n_estimators', [100, 150]),
            'max_depth': parameters.get('rf_max_depths', [5, 10])
        }
        
        rf_model = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        rf_grid = GridSearchCV(
            rf_model,
            param_grid=rf_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        rf_grid.fit(X_train, y_train)
        
        trained_models['RandomForestRegressor'] = {
            'model': rf_grid.best_estimator_,
            'train_r2': rf_grid.best_score_,
            'best_params': rf_grid.best_params_,
            'grid_search': True,
            'cv_results': rf_grid.cv_results_
        }
        
        logger.info(f"✓ RandomForestRegressor entrenado con GridSearchCV")
        logger.info(f"  Mejor n_estimators: {rf_grid.best_params_['n_estimators']}")
        logger.info(f"  Mejor max_depth: {rf_grid.best_params_['max_depth']}")
        logger.info(f"  Mejor CV R²: {rf_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando RandomForestRegressor: {e}")
        trained_models['RandomForestRegressor'] = None
    
    # ========== RESUMEN FINAL ==========
    logger.info("\n" + "=" * 70)
    logger.info("RESUMEN DE ENTRENAMIENTO")
    logger.info("=" * 70)
    
    for model_name, model_info in trained_models.items():
        if model_info is not None:
            logger.info(f"\n{model_name}:")
            logger.info(f"  Train/CV R²: {model_info['train_r2']:.4f}")
            if model_info['best_params']:
                logger.info(f"  Mejores parámetros: {model_info['best_params']}")
        else:
            logger.warning(f"\n{model_name}: FALLÓ")
    
    logger.info("\n" + "=" * 70)
    
    return trained_models


def train_regression_model(X_train: pd.DataFrame, y_train: pd.Series, parameters: Dict[str, Any]) -> Any:
    """
    Entrena modelo de regresión para predicción de precios.
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento  
        parameters: Parámetros del modelo
        
    Returns:
        Modelo entrenado
    """
    logger.info("Entrenando modelo de regresión")
    
    model_config = parameters.get('regression_model', {})
    model_type = model_config.get('type', 'RandomForestRegressor')
    model_params = model_config.get('params', {})
    
    # Seleccionar modelo
    if model_type == 'RandomForestRegressor':
        model = RandomForestRegressor(**model_params)
    elif model_type == 'LinearRegression':
        model = LinearRegression()
    else:
        logger.warning(f"Tipo de modelo {model_type} no reconocido, usando RandomForest")
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # Entrenar
    model.fit(X_train, y_train)
    
    logger.info(f"Modelo {model_type} entrenado exitosamente")
    return model


def evaluate_regression_model(
    model: Any, 
    X_test: pd.DataFrame, 
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evalúa modelo de regresión y retorna métricas.
    
    Args:
        model: Modelo entrenado
        X_test: Features de prueba
        y_test: Target de prueba
        
    Returns:
        Diccionario con métricas de evaluación
    """
    logger.info("Evaluando modelo de regresión")
    
    # Predicciones
    y_pred = model.predict(X_test)
    
    # Calcular métricas
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Calcular MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    metrics = {
        'r2_score': r2,
        'mae': mae,
        'rmse': rmse,
        'mape': mape
    }
    
    # Log métricas
    logger.info(f"Métricas del modelo:")
    logger.info(f"  R² Score: {r2:.3f}")
    logger.info(f"  MAE: ${mae:.2f}")
    logger.info(f"  RMSE: ${rmse:.2f}")
    logger.info(f"  MAPE: {mape:.2f}%")
    
    return metrics


def evaluate_regression_models(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame, 
    y_test: pd.Series
) -> pd.DataFrame:
    """
    Evalúa todos los modelos de regresión entrenados y retorna DataFrame con métricas.
    
    Args:
        models_dict: Diccionario con modelos entrenados
        X_test: Features de prueba
        y_test: Target de prueba
        
    Returns:
        DataFrame con métricas de evaluación por modelo (R², MAE, RMSE, CV scores, etc.)
    """
    logger.info("\n" + "=" * 70)
    logger.info("EVALUANDO MODELOS EN TEST SET")
    logger.info("=" * 70)
    
    # Lista para almacenar todas las métricas
    metrics_list = []
    
    for model_name, model_info in models_dict.items():
        if model_info is None:
            logger.warning(f"\n[{model_name}] Modelo no disponible (falló entrenamiento)")
            continue
        
        try:
            logger.info(f"\n[{model_name}] Evaluando...")
            
            model = model_info['model']
            
            # Predicciones
            y_pred = model.predict(X_test)
            
            # Calcular métricas básicas
            r2_test = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            # Métricas de entrenamiento/CV
            train_r2 = model_info['train_r2']
            best_params = model_info['best_params']
            
            # Extraer métricas de GridSearchCV si están disponibles
            mean_test_score = None
            std_test_score = None
            mean_std_formatted = None
            
            if model_info['grid_search'] and 'cv_results' in model_info:
                cv_results = model_info['cv_results']
                # best_score_ es el mejor mean_test_score
                best_index = np.argmax(cv_results['mean_test_score'])
                mean_test_score = cv_results['mean_test_score'][best_index]
                std_test_score = cv_results['std_test_score'][best_index]
                mean_std_formatted = f"{mean_test_score:.4f}±{std_test_score:.4f}"
            
            # Crear diccionario de métricas
            metrics = {
                'Model': model_name,
                'R2_Test': r2_test,
                'R2_Train_CV': train_r2,
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape,
                'GridSearch': 'Yes' if model_info['grid_search'] else 'No',
                'Best_Params': str(best_params) if best_params else 'N/A',
                'CV_Mean_Score': mean_test_score,
                'CV_Std_Score': std_test_score,
                'Mean±Std': mean_std_formatted if mean_std_formatted else 'N/A'
            }
            
            metrics_list.append(metrics)
            
            # Log métricas
            logger.info(f"  Test R²: {r2_test:.4f}")
            logger.info(f"  Train/CV R²: {train_r2:.4f}")
            logger.info(f"  MAE: ${mae:.2f}")
            logger.info(f"  RMSE: ${rmse:.2f}")
            logger.info(f"  MAPE: {mape:.2f}%")
            
            if mean_std_formatted:
                logger.info(f"  CV Score: {mean_std_formatted}")
            
            # Detectar overfitting
            overfit_delta = train_r2 - r2_test
            if overfit_delta > 0.1:
                logger.warning(f"  ⚠ Posible overfitting detectado (Δ R²: {overfit_delta:.4f})")
            elif overfit_delta < -0.05:
                logger.warning(f"  ⚠ Posible underfitting detectado (Δ R²: {overfit_delta:.4f})")
            
        except Exception as e:
            logger.error(f"  ✗ Error evaluando {model_name}: {e}")
            # Agregar entrada con valores nulos
            metrics_list.append({
                'Model': model_name,
                'R2_Test': None,
                'R2_Train_CV': None,
                'MAE': None,
                'RMSE': None,
                'MAPE': None,
                'GridSearch': 'Error',
                'Best_Params': 'Error',
                'CV_Mean_Score': None,
                'CV_Std_Score': None,
                'Mean±Std': 'Error'
            })
    
    # Crear DataFrame con todas las métricas
    metrics_df = pd.DataFrame(metrics_list)
    
    # Ordenar por R² Test (descendente)
    metrics_df = metrics_df.sort_values('R2_Test', ascending=False).reset_index(drop=True)
    
    # ========== MOSTRAR TABLA DE RESULTADOS ==========
    logger.info("\n" + "=" * 70)
    logger.info("TABLA DE MÉTRICAS COMPARATIVA")
    logger.info("=" * 70)
    logger.info("\n" + metrics_df.to_string(index=True))
    
    # ========== RANKING DE MODELOS ==========
    logger.info("\n" + "=" * 70)
    logger.info("RANKING DE MODELOS (por R² en Test)")
    logger.info("=" * 70)
    
    for rank, row in enumerate(metrics_df.itertuples(), 1):
        if pd.notna(row.R2_Test):
            logger.info(f"{rank}. {row.Model}: R²={row.R2_Test:.4f}, MAE=${row.MAE:.2f}, RMSE=${row.RMSE:.2f}")
    
    # Identificar mejor modelo
    if not metrics_df.empty and pd.notna(metrics_df.iloc[0]['R2_Test']):
        best_row = metrics_df.iloc[0]
        logger.info(f"\n🏆 MEJOR MODELO: {best_row['Model']}")
        logger.info(f"   R² Test: {best_row['R2_Test']:.4f}")
        logger.info(f"   R² Train/CV: {best_row['R2_Train_CV']:.4f}")
        logger.info(f"   MAE: ${best_row['MAE']:.2f}")
        logger.info(f"   RMSE: ${best_row['RMSE']:.2f}")
        logger.info(f"   MAPE: {best_row['MAPE']:.2f}%")
        if best_row['Best_Params'] != 'N/A':
            logger.info(f"   Parámetros: {best_row['Best_Params']}")
        if best_row['Mean±Std'] != 'N/A':
            logger.info(f"   CV Score: {best_row['Mean±Std']}")
    
    logger.info("=" * 70 + "\n")
    
    return metrics_df


def train_classification_model(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    parameters: Dict[str, Any]
) -> Any:
    """
    Entrena modelo de clasificación (ej: superhost).
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        parameters: Parámetros del modelo
        
    Returns:
        Modelo entrenado
    """
    logger.info("Entrenando modelo de clasificación")
    
    model_config = parameters.get('classification_model', {})
    model_type = model_config.get('type', 'RandomForestClassifier')
    model_params = model_config.get('params', {})
    
    # Seleccionar modelo
    if model_type == 'RandomForestClassifier':
        model = RandomForestClassifier(**model_params)
    elif model_type == 'LogisticRegression':
        model = LogisticRegression(random_state=42)
    else:
        logger.warning(f"Tipo de modelo {model_type} no reconocido, usando RandomForest")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Entrenar
    model.fit(X_train, y_train)
    
    logger.info(f"Modelo de clasificación {model_type} entrenado exitosamente")
    return model
