import logging
import pandas as pd
import numpy as np
from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def train_classification_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Entrena múltiples modelos de clasificación con GridSearchCV.
    
    Se entrenan 5 modelos:
    1. LogisticRegression con GridSearch (C)
    2. SVC con GridSearch (C, kernel)
    3. KNeighborsClassifier con GridSearch (n_neighbors)
    4. DecisionTreeClassifier con GridSearch (max_depth)
    5. RandomForestClassifier con GridSearch (n_estimators, max_depth)
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        parameters: Parámetros de configuración
        
    Returns:
        Diccionario con los 5 modelos entrenados y sus métricas
    """
    logger.info("=" * 70)
    logger.info("ENTRENANDO MÚLTIPLES MODELOS DE CLASIFICACIÓN")
    logger.info("=" * 70)
    
    # Configuración de GridSearchCV
    cv_folds = parameters.get('cv_folds', 5)
    scoring = parameters.get('classification_scoring', 'f1_weighted')
    random_state = parameters.get('random_state', 42)
    
    # Diccionario para almacenar todos los modelos
    trained_models = {}
    
    # ========== 1. LOGISTIC REGRESSION (Con GridSearch) ==========
    logger.info("\n[1/5] Entrenando LogisticRegression con GridSearchCV...")
    try:
        lr_params = {
            'C': parameters.get('lr_C', [0.1, 1.0, 10.0]),
            'max_iter': [1000],
            'random_state': [random_state]
        }
        
        lr_model = LogisticRegression(solver='liblinear')
        lr_grid = GridSearchCV(
            lr_model,
            param_grid=lr_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        lr_grid.fit(X_train, y_train)
        
        trained_models['LogisticRegression'] = {
            'model': lr_grid.best_estimator_,
            'train_score': lr_grid.best_score_,
            'best_params': lr_grid.best_params_,
            'grid_search': True,
            'cv_results': lr_grid.cv_results_
        }
        
        logger.info(f"✓ LogisticRegression entrenado con GridSearchCV")
        logger.info(f"  Mejor C: {lr_grid.best_params_['C']}")
        logger.info(f"  Mejor CV F1: {lr_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando LogisticRegression: {e}")
        trained_models['LogisticRegression'] = None
    
    # ========== 2. SVC (Con GridSearch) ==========
    logger.info("\n[2/5] Entrenando SVC con GridSearchCV...")
    try:
        svc_params = {
            'C': parameters.get('svc_C', [0.1, 1.0]),
            'kernel': parameters.get('svc_kernel', ['linear', 'rbf']),
            'random_state': [random_state]
        }
        
        svc_model = SVC(probability=True)  # probability=True para ROC-AUC
        svc_grid = GridSearchCV(
            svc_model,
            param_grid=svc_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        logger.info("  Advertencia: SVC puede tardar varios minutos...")
        svc_grid.fit(X_train, y_train)
        
        trained_models['SVC'] = {
            'model': svc_grid.best_estimator_,
            'train_score': svc_grid.best_score_,
            'best_params': svc_grid.best_params_,
            'grid_search': True,
            'cv_results': svc_grid.cv_results_
        }
        
        logger.info(f"✓ SVC entrenado con GridSearchCV")
        logger.info(f"  Mejor C: {svc_grid.best_params_['C']}")
        logger.info(f"  Mejor kernel: {svc_grid.best_params_['kernel']}")
        logger.info(f"  Mejor CV F1: {svc_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando SVC: {e}")
        trained_models['SVC'] = None
    
    # ========== 3. K-NEIGHBORS CLASSIFIER (Con GridSearch) ==========
    logger.info("\n[3/5] Entrenando KNeighborsClassifier con GridSearchCV...")
    try:
        knn_params = {
            'n_neighbors': parameters.get('knn_n_neighbors', [3, 5, 7])
        }
        
        knn_model = KNeighborsClassifier()
        knn_grid = GridSearchCV(
            knn_model,
            param_grid=knn_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        knn_grid.fit(X_train, y_train)
        
        trained_models['KNeighborsClassifier'] = {
            'model': knn_grid.best_estimator_,
            'train_score': knn_grid.best_score_,
            'best_params': knn_grid.best_params_,
            'grid_search': True,
            'cv_results': knn_grid.cv_results_
        }
        
        logger.info(f"✓ KNeighborsClassifier entrenado con GridSearchCV")
        logger.info(f"  Mejor n_neighbors: {knn_grid.best_params_['n_neighbors']}")
        logger.info(f"  Mejor CV F1: {knn_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando KNeighborsClassifier: {e}")
        trained_models['KNeighborsClassifier'] = None
    
    # ========== 4. DECISION TREE CLASSIFIER (Con GridSearch) ==========
    logger.info("\n[4/5] Entrenando DecisionTreeClassifier con GridSearchCV...")
    try:
        dt_params = {
            'max_depth': parameters.get('dt_max_depths', [5, 10, 15]),
            'random_state': [random_state]
        }
        
        dt_model = DecisionTreeClassifier()
        dt_grid = GridSearchCV(
            dt_model,
            param_grid=dt_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        dt_grid.fit(X_train, y_train)
        
        trained_models['DecisionTreeClassifier'] = {
            'model': dt_grid.best_estimator_,
            'train_score': dt_grid.best_score_,
            'best_params': dt_grid.best_params_,
            'grid_search': True,
            'cv_results': dt_grid.cv_results_
        }
        
        logger.info(f"✓ DecisionTreeClassifier entrenado con GridSearchCV")
        logger.info(f"  Mejor max_depth: {dt_grid.best_params_['max_depth']}")
        logger.info(f"  Mejor CV F1: {dt_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando DecisionTreeClassifier: {e}")
        trained_models['DecisionTreeClassifier'] = None
    
    # ========== 5. RANDOM FOREST CLASSIFIER (Con GridSearch) ==========
    logger.info("\n[5/5] Entrenando RandomForestClassifier con GridSearchCV...")
    try:
        rf_params = {
            'n_estimators': parameters.get('rf_n_estimators', [100, 150]),
            'max_depth': parameters.get('rf_max_depths', [5, 10]),
            'random_state': [random_state]
        }
        
        rf_model = RandomForestClassifier(n_jobs=-1)
        rf_grid = GridSearchCV(
            rf_model,
            param_grid=rf_params,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        rf_grid.fit(X_train, y_train)
        
        trained_models['RandomForestClassifier'] = {
            'model': rf_grid.best_estimator_,
            'train_score': rf_grid.best_score_,
            'best_params': rf_grid.best_params_,
            'grid_search': True,
            'cv_results': rf_grid.cv_results_
        }
        
        logger.info(f"✓ RandomForestClassifier entrenado con GridSearchCV")
        logger.info(f"  Mejor n_estimators: {rf_grid.best_params_['n_estimators']}")
        logger.info(f"  Mejor max_depth: {rf_grid.best_params_['max_depth']}")
        logger.info(f"  Mejor CV F1: {rf_grid.best_score_:.4f}")
        
    except Exception as e:
        logger.error(f"✗ Error entrenando RandomForestClassifier: {e}")
        trained_models['RandomForestClassifier'] = None
    
    # ========== RESUMEN FINAL ==========
    logger.info("\n" + "=" * 70)
    logger.info("RESUMEN DE ENTRENAMIENTO")
    logger.info("=" * 70)
    
    for model_name, model_info in trained_models.items():
        if model_info is not None:
            logger.info(f"\n{model_name}:")
            logger.info(f"  Train/CV F1: {model_info['train_score']:.4f}")
            if model_info['best_params']:
                logger.info(f"  Mejores parámetros: {model_info['best_params']}")
        else:
            logger.warning(f"\n{model_name}: FALLÓ")
    
    logger.info("\n" + "=" * 70)
    
    return trained_models


def evaluate_classification_models(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evalúa todos los modelos de clasificación entrenados.
    
    Args:
        models_dict: Diccionario con modelos entrenados
        X_test: Features de prueba
        y_test: Target de prueba
        
    Returns:
        Tuple con:
        - DataFrame con métricas de evaluación por modelo
        - DataFrame con matriz de confusión del mejor modelo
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
            
            # Predicciones de probabilidad (si está disponible)
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calcular métricas básicas
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # AUC-ROC si hay probabilidades
            auc_roc = None
            if y_pred_proba is not None:
                try:
                    auc_roc = roc_auc_score(y_test, y_pred_proba)
                except:
                    auc_roc = None
            
            # Métricas de entrenamiento/CV
            train_score = model_info['train_score']
            best_params = model_info['best_params']
            
            # Extraer métricas de GridSearchCV si están disponibles
            mean_cv_score = None
            std_cv_score = None
            mean_std_formatted = None
            
            if model_info['grid_search'] and 'cv_results' in model_info:
                cv_results = model_info['cv_results']
                best_index = np.argmax(cv_results['mean_test_score'])
                mean_cv_score = cv_results['mean_test_score'][best_index]
                std_cv_score = cv_results['std_test_score'][best_index]
                mean_std_formatted = f"{mean_cv_score:.4f}±{std_cv_score:.4f}"
            
            # Crear diccionario de métricas
            metrics = {
                'Model': model_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1_Score_Test': f1,
                'F1_Score_Train_CV': train_score,
                'AUC_ROC': auc_roc if auc_roc else None,
                'GridSearch': 'Yes' if model_info['grid_search'] else 'No',
                'Best_Params': str(best_params) if best_params else 'N/A',
                'CV_Mean_Score': mean_cv_score,
                'CV_Std_Score': std_cv_score,
                'Mean±Std': mean_std_formatted if mean_std_formatted else 'N/A'
            }
            
            metrics_list.append(metrics)
            
            # Log métricas
            logger.info(f"  Accuracy: {accuracy:.4f}")
            logger.info(f"  Precision: {precision:.4f}")
            logger.info(f"  Recall: {recall:.4f}")
            logger.info(f"  F1-Score Test: {f1:.4f}")
            logger.info(f"  F1-Score Train/CV: {train_score:.4f}")
            if auc_roc:
                logger.info(f"  AUC-ROC: {auc_roc:.4f}")
            if mean_std_formatted:
                logger.info(f"  CV Score: {mean_std_formatted}")
            
            # Detectar overfitting
            overfit_delta = train_score - f1
            if overfit_delta > 0.1:
                logger.warning(f"  ⚠ Posible overfitting detectado (Δ F1: {overfit_delta:.4f})")
            elif overfit_delta < -0.05:
                logger.warning(f"  ⚠ Posible underfitting detectado (Δ F1: {overfit_delta:.4f})")
            
            # Matriz de confusión
            cm = confusion_matrix(y_test, y_pred)
            logger.info(f"  Matriz de Confusión: [[TN={cm[0,0]}, FP={cm[0,1]}], [FN={cm[1,0]}, TP={cm[1,1]}]]")
            
        except Exception as e:
            logger.error(f"  ✗ Error evaluando {model_name}: {e}")
            metrics_list.append({
                'Model': model_name,
                'Accuracy': None,
                'Precision': None,
                'Recall': None,
                'F1_Score_Test': None,
                'F1_Score_Train_CV': None,
                'AUC_ROC': None,
                'GridSearch': 'Error',
                'Best_Params': 'Error',
                'CV_Mean_Score': None,
                'CV_Std_Score': None,
                'Mean±Std': 'Error'
            })
    
    # Crear DataFrame con todas las métricas
    metrics_df = pd.DataFrame(metrics_list)
    
    # Ordenar por F1-Score Test (descendente)
    metrics_df = metrics_df.sort_values('F1_Score_Test', ascending=False).reset_index(drop=True)
    
    # ========== MOSTRAR TABLA DE RESULTADOS ==========
    logger.info("\n" + "=" * 70)
    logger.info("TABLA DE MÉTRICAS COMPARATIVA")
    logger.info("=" * 70)
    logger.info("\n" + metrics_df.to_string(index=True))
    
    # ========== RANKING DE MODELOS ==========
    logger.info("\n" + "=" * 70)
    logger.info("RANKING DE MODELOS (por F1-Score en Test)")
    logger.info("=" * 70)
    
    for rank, row in enumerate(metrics_df.itertuples(), 1):
        if pd.notna(row.F1_Score_Test):
            auc_str = f"{row.AUC_ROC:.4f}" if pd.notna(row.AUC_ROC) else 'N/A'
            logger.info(f"{rank}. {row.Model}: F1={row.F1_Score_Test:.4f}, Acc={row.Accuracy:.4f}, AUC={auc_str}")
    
    # Identificar mejor modelo y generar su matriz de confusión
    best_confusion_matrix_df = None
    
    if not metrics_df.empty and pd.notna(metrics_df.iloc[0]['F1_Score_Test']):
        best_row = metrics_df.iloc[0]
        best_model_name = best_row['Model']
        
        logger.info(f"\n🏆 MEJOR MODELO: {best_model_name}")
        logger.info(f"   F1-Score Test: {best_row['F1_Score_Test']:.4f}")
        logger.info(f"   F1-Score Train/CV: {best_row['F1_Score_Train_CV']:.4f}")
        logger.info(f"   Accuracy: {best_row['Accuracy']:.4f}")
        logger.info(f"   Precision: {best_row['Precision']:.4f}")
        logger.info(f"   Recall: {best_row['Recall']:.4f}")
        if pd.notna(best_row['AUC_ROC']):
            logger.info(f"   AUC-ROC: {best_row['AUC_ROC']:.4f}")
        if best_row['Best_Params'] != 'N/A':
            logger.info(f"   Parámetros: {best_row['Best_Params']}")
        if best_row['Mean±Std'] != 'N/A':
            logger.info(f"   CV Score: {best_row['Mean±Std']}")
        
        # Generar matriz de confusión del mejor modelo
        try:
            best_model_info = models_dict[best_model_name]
            if best_model_info is not None:
                best_model = best_model_info['model']
                y_pred_best = best_model.predict(X_test)
                cm_best = confusion_matrix(y_test, y_pred_best)
                
                # Crear DataFrame con la matriz de confusión
                best_confusion_matrix_df = pd.DataFrame(
                    cm_best,
                    index=['Actual_Negative', 'Actual_Positive'],
                    columns=['Predicted_Negative', 'Predicted_Positive']
                )
                
                logger.info("\n📊 MATRIZ DE CONFUSIÓN DEL MEJOR MODELO:")
                logger.info(f"\n{best_confusion_matrix_df.to_string()}")
                logger.info(f"\nTrue Negatives (TN): {cm_best[0,0]}")
                logger.info(f"False Positives (FP): {cm_best[0,1]}")
                logger.info(f"False Negatives (FN): {cm_best[1,0]}")
                logger.info(f"True Positives (TP): {cm_best[1,1]}")
                
        except Exception as e:
            logger.error(f"Error generando matriz de confusión del mejor modelo: {e}")
            # Crear DataFrame vacío si falla
            best_confusion_matrix_df = pd.DataFrame()
    
    logger.info("=" * 70 + "\n")
    
    return metrics_df, best_confusion_matrix_df
