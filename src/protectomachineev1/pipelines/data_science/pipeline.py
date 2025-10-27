from kedro.pipeline import Node, Pipeline, node

from .nodes import (
    prepare_features,
    split_data, 
    train_regression_models,
    evaluate_regression_models,
    train_regression_model,
    evaluate_regression_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    """
    Pipeline de Data Science para predicción de precios.
    
    Entrena 5 modelos de regresión con GridSearchCV:
    - LinearRegression (baseline)
    - Ridge (regularización L2)
    - Lasso (regularización L1)
    - DecisionTreeRegressor
    - RandomForestRegressor
    
    Las métricas de evaluación se guardan en un CSV para análisis posterior.
    """
    return Pipeline(
        [
            node(
                func=prepare_features,
                inputs=["model_input_table", "params:model_options"],
                outputs="features_engineered",
                name="prepare_features_node",
                tags=["feature_engineering"],
            ),
            node(
                func=split_data,
                inputs=["features_engineered", "params:model_options"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
                tags=["data_splitting"],
            ),
            node(
                func=train_regression_models,
                inputs=["X_train", "y_train", "params:model_options"],
                outputs="trained_models_dict",
                name="train_regression_models_node",
                tags=["model_training", "grid_search"],
            ),
            node(
                func=evaluate_regression_models,
                inputs=["trained_models_dict", "X_test", "y_test"],
                outputs="regression_metrics",
                name="evaluate_regression_models_node",
                tags=["model_evaluation", "metrics"],
            ),
        ]
    )
