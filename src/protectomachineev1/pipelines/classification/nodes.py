import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support
)

logger = logging.getLogger(__name__)


def prepare_classification_target(
    data: pd.DataFrame, 
    parameters: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepara el target de clasificación (host_is_superhost) y divide los datos.
    
    Este nodo maneja específicamente:
    - Transformación de host_is_superhost a valores binarios (0 y 1)
    - Limpieza de valores nulos en el target
    - División de datos en train/test con estratificación
    
    Args:
        data: DataFrame con datos procesados (model_input_table)
        parameters: Parámetros de configuración con features y split config
        
    Returns:
        Tuple con (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Preparando target de clasificación para {len(data)} registros")
    
    df = data.copy()
    
    # 1. Identificar columna target
    target_col = parameters.get('classification_target', 'host_is_superhost_cleaned')
    
    # Fallback a versión sin '_cleaned' si no existe
    if target_col not in df.columns:
        target_col = 'host_is_superhost'
        logger.warning(f"Usando columna alternativa: {target_col}")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' no encontrada. Columnas disponibles: {df.columns.tolist()}")
    
    # 2. Transformar target a binario
    logger.info(f"Transformando columna {target_col} a valores binarios")
    logger.info(f"Tipo de datos: {df[target_col].dtype}, valores únicos: {df[target_col].unique()}")
    
    # Detectar tipo de datos actual
    if df[target_col].dtype == 'bool':
        # Convertir booleano a int directamente
        df['target_binary'] = df[target_col].astype(int)
        logger.info(f"Columna convertida de boolean dtype a int")
    elif df[target_col].dtype == 'object':
        # Puede contener booleanos Python (True/False) u otros valores
        # Intentar conversión directa primero
        try:
            # Si son booleanos Python en dtype object, esto funcionará
            df['target_binary'] = df[target_col].map({True: 1, False: 0, None: None})
            
            # Si quedan NaN y había strings, intentar mapeo de strings
            if df['target_binary'].isna().sum() > df[target_col].isna().sum():
                string_mapping = {
                    't': 1, 'f': 0,
                    'T': 1, 'F': 0,
                    'true': 1, 'false': 0,
                    'True': 1, 'False': 0,
                    'TRUE': 1, 'FALSE': 0,
                    '1': 1, '0': 0,
                    'yes': 1, 'no': 0,
                    'Yes': 1, 'No': 0
                }
                df['target_binary'] = df['target_binary'].combine_first(
                    df[target_col].map(string_mapping)
                )
            logger.info(f"Columna object convertida a int (booleanos Python o strings)")
        except Exception as e:
            logger.warning(f"Error en conversión: {e}, intentando mapeo de strings")
            mapping = {
                't': 1, 'f': 0,
                'T': 1, 'F': 0,
                'true': 1, 'false': 0,
                'True': 1, 'False': 0,
                'TRUE': 1, 'FALSE': 0,
                '1': 1, '0': 0,
                'yes': 1, 'no': 0,
                'Yes': 1, 'No': 0
            }
            df['target_binary'] = df[target_col].map(mapping)
    else:
        # Asumir que ya es numérico
        df['target_binary'] = df[target_col]
        logger.info(f"Columna ya es numérica")
    
    # 3. Manejar valores nulos
    initial_size = len(df)
    null_count = df['target_binary'].isna().sum()
    
    if null_count > 0:
        logger.warning(f"Encontrados {null_count} valores nulos en target ({null_count/initial_size*100:.1f}%)")
        
        # Opción 1: Eliminar registros con target nulo (recomendado para clasificación)
        df = df.dropna(subset=['target_binary'])
        logger.info(f"Registros eliminados por target nulo: {initial_size - len(df)}")
    
    # Convertir a int y validar valores
    df['target_binary'] = df['target_binary'].astype(int)
    unique_values = df['target_binary'].unique()
    
    if not set(unique_values).issubset({0, 1}):
        logger.error(f"Valores inesperados en target: {unique_values}")
        # Forzar valores a 0 o 1
        df['target_binary'] = df['target_binary'].apply(lambda x: 1 if x > 0 else 0)
    
    # Log de distribución de clases
    value_counts = df['target_binary'].value_counts()
    logger.info(f"Distribución del target:")
    logger.info(f"  Clase 0 (No Superhost): {value_counts.get(0, 0)} ({value_counts.get(0, 0)/len(df)*100:.1f}%)")
    logger.info(f"  Clase 1 (Superhost): {value_counts.get(1, 0)} ({value_counts.get(1, 0)/len(df)*100:.1f}%)")
    
    # Verificar balance de clases
    minority_class_pct = min(value_counts.to_dict().values()) / len(df) * 100
    if minority_class_pct < 10:
        logger.warning(f"¡Dataset desbalanceado! Clase minoritaria: {minority_class_pct:.1f}%")
        logger.warning("Considerar usar class_weight='balanced' en el modelo")
    
    # 4. Preparar features
    # Construir lista de features
    numeric_features = parameters.get('numeric_features', [])
    categorical_features = parameters.get('categorical_features', [])
    
    all_features = []
    
    # Agregar features numéricas disponibles
    for feature in numeric_features:
        if feature in df.columns:
            all_features.append(feature)
    
    # Agregar features categóricas (versión encoded si existe)
    for cat_feature in categorical_features:
        if cat_feature == target_col:
            continue  # Saltar el target
        
        # Buscar versión encoded
        encoded_feature = f'{cat_feature}_encoded'
        if encoded_feature in df.columns:
            all_features.append(encoded_feature)
        elif cat_feature in df.columns:
            # Si no está encoded, hacer encoding ahora
            logger.info(f"Encoding categórica: {cat_feature}")
            le = LabelEncoder()
            df[encoded_feature] = le.fit_transform(df[cat_feature].astype(str).fillna('Unknown'))
            all_features.append(encoded_feature)
    
    logger.info(f"Features seleccionadas para clasificación: {len(all_features)}")
    logger.info(f"Lista de features: {all_features}")
    
    # Verificar que todas las features existen
    missing_features = [f for f in all_features if f not in df.columns]
    if missing_features:
        logger.error(f"Features faltantes: {missing_features}")
        raise ValueError(f"Features no encontradas en datos: {missing_features}")
    
    # 5. Preparar X e y
    X = df[all_features].copy()
    y = df['target_binary'].copy()
    
    # Manejar valores nulos en X
    if X.isna().any().any():
        null_counts = X.isna().sum()
        logger.warning(f"Valores nulos en features:\n{null_counts[null_counts > 0]}")
        
        # Imputar con mediana para numéricas
        for feature in all_features:
            if X[feature].isna().any():
                if X[feature].dtype in ['int64', 'float64']:
                    median_val = X[feature].median()
                    X[feature] = X[feature].fillna(median_val)
                    logger.info(f"  {feature}: imputado con mediana {median_val}")
                else:
                    mode_val = X[feature].mode()[0] if not X[feature].mode().empty else 0
                    X[feature] = X[feature].fillna(mode_val)
                    logger.info(f"  {feature}: imputado con moda {mode_val}")
    
    # 6. División train/test con estratificación
    test_size = parameters.get('test_size', 0.2)
    random_state = parameters.get('random_state', 42)
    
    logger.info(f"Dividiendo datos: {(1-test_size)*100:.0f}% train / {test_size*100:.0f}% test")
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y  # Mantener proporción de clases
        )
    except ValueError as e:
        logger.warning(f"No se pudo estratificar (posible clase con pocos samples): {e}")
        logger.warning("Dividiendo sin estratificación")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )
    
    # 7. Log de resultados
    logger.info("=" * 50)
    logger.info("DIVISIÓN DE DATOS COMPLETADA")
    logger.info(f"Train set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    logger.info(f"Test set:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    logger.info(f"\nDistribución Train:")
    train_dist = y_train.value_counts()
    for cls, count in train_dist.items():
        logger.info(f"  Clase {cls}: {count} ({count/len(y_train)*100:.1f}%)")
    logger.info(f"\nDistribución Test:")
    test_dist = y_test.value_counts()
    for cls, count in test_dist.items():
        logger.info(f"  Clase {cls}: {count} ({count/len(y_test)*100:.1f}%)")
    logger.info(f"\nShape de X_train: {X_train.shape}")
    logger.info(f"Shape de X_test:  {X_test.shape}")
    logger.info("=" * 50)
    
    return X_train, X_test, y_train, y_test


def prepare_classification_features(data: pd.DataFrame, parameters: Dict[str, Any]) -> pd.DataFrame:
    """
    Prepara features específicamente para clasificación de superhost.
    
    Args:
        data: DataFrame con datos procesados
        parameters: Parámetros de configuración
        
    Returns:
        DataFrame con features preparadas para clasificación
    """
    logger.info(f"Preparando features para clasificación de {len(data)} registros")
    
    # Crear DataFrame de features
    feature_data = data.copy()
    
    # Verificar que existe el target de clasificación
    target_col = parameters.get('classification_target', 'host_is_superhost_cleaned')
    if target_col not in feature_data.columns:
        raise ValueError(f"Target column '{target_col}' no encontrada en los datos")
    
    # Filtrar registros con target válido (no nulos)
    initial_size = len(feature_data)
    feature_data = feature_data.dropna(subset=[target_col])
    logger.info(f"Registros con target válido: {initial_size} -> {len(feature_data)}")
    
    # Procesar features categóricas con Label Encoding
    categorical_features = parameters.get('categorical_features', [])
    for cat_feature in categorical_features:
        if cat_feature in feature_data.columns:
            # Convertir a string y manejar valores nulos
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
    
    logger.info(f"Features de clasificación preparadas. Shape: {feature_data.shape}")
    return feature_data


def split_classification_data(data: pd.DataFrame, parameters: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide datos en conjuntos de entrenamiento y prueba para clasificación.
    
    Args:
        data: DataFrame con features preparadas
        parameters: Parámetros de configuración
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info("Dividiendo datos en train/test para clasificación")
    
    # Obtener target de clasificación
    target_column = parameters.get('classification_target', 'host_is_superhost_cleaned')
    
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
    for cat_feature in categorical_features:
        encoded_feature = f'{cat_feature}_encoded'
        if encoded_feature in data.columns:
            all_features.append(encoded_feature)
    
    logger.info(f"Features seleccionadas para clasificación: {len(all_features)}")
    logger.info(f"Features: {all_features}")
    
    # Preparar X e y
    X = data[all_features].copy()
    y = data[target_column].copy()
    
    # Convertir target a binario si es necesario
    if y.dtype == 'object' or y.dtype == 'string':
        # Mapear valores de texto a binario
        y = y.map({'t': 1, 'f': 0, True: 1, False: 0, 'True': 1, 'False': 0})
        y = y.fillna(0).astype(int)
    
    # División train/test
    test_size = parameters.get('test_size', 0.2)
    random_state = parameters.get('random_state', 42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Mantener proporción de clases
    )
    
    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    logger.info(f"Train distribution: {y_train.value_counts().to_dict()}")
    logger.info(f"Test distribution: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def train_classification_model(X_train: pd.DataFrame, y_train: pd.Series, parameters: Dict[str, Any]) -> Any:
    """
    Entrena modelo de clasificación para predecir superhost.
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        parameters: Parámetros de configuración
        
    Returns:
        Modelo entrenado
    """
    logger.info("Entrenando modelo de clasificación")
    
    # Configuración del modelo
    model_config = parameters.get('classification_model', {})
    model_type = model_config.get('type', 'RandomForestClassifier')
    model_params = model_config.get('params', {})
    
    # Crear modelo según configuración
    if model_type == 'RandomForestClassifier':
        model = RandomForestClassifier(**model_params)
    elif model_type == 'LogisticRegression':
        model = LogisticRegression(**model_params)
    else:
        logger.warning(f"Tipo de modelo desconocido: {model_type}. Usando RandomForestClassifier")
        model = RandomForestClassifier()
    
    # Entrenar modelo
    logger.info(f"Entrenando {model_type} con {len(X_train)} samples")
    model.fit(X_train, y_train)
    
    # Log de feature importance si está disponible
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("Top 10 features más importantes:")
        for _, row in importances.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    logger.info("Modelo de clasificación entrenado exitosamente")
    return model


def evaluate_classification_model(
    model: Any, 
    X_test: pd.DataFrame, 
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evalúa el modelo de clasificación y reporta métricas.
    
    Args:
        model: Modelo entrenado
        X_test: Features de prueba
        y_test: Target de prueba
        
    Returns:
        Diccionario con métricas de evaluación
    """
    logger.info("Evaluando modelo de clasificación")
    
    # Predicciones
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Métricas básicas
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    # AUC-ROC si hay probabilidades
    auc_roc = None
    if y_pred_proba is not None:
        auc_roc = roc_auc_score(y_test, y_pred_proba)
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    
    # Log de resultados
    logger.info("=== RESULTADOS DE CLASIFICACIÓN ===")
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1-Score: {f1:.4f}")
    if auc_roc:
        logger.info(f"AUC-ROC: {auc_roc:.4f}")
    
    logger.info("\nMatriz de Confusión:")
    logger.info(f"  [[TN={cm[0,0]}, FP={cm[0,1]}],")
    logger.info(f"   [FN={cm[1,0]}, TP={cm[1,1]}]]")
    
    logger.info("\nReporte detallado:")
    logger.info(f"\n{classification_report(y_test, y_pred)}")
    
    # Retornar métricas para posible uso posterior
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
    }
    
    if auc_roc:
        metrics['auc_roc'] = auc_roc
    
    return metrics
