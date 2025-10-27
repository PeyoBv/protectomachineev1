from kedro.pipeline import Pipeline, node

from .nodes import (
    train_classification_models,
    evaluate_classification_models,
)


def create_pipeline(**kwargs) -> Pipeline:
    """
    Pipeline de clasificación avanzado para predecir host_is_superhost.
    
    Entrena 5 modelos de clasificación con GridSearchCV:
    - LogisticRegression (regularización C)
    - SVC (kernel y C)
    - KNeighborsClassifier (n_neighbors)
    - DecisionTreeClassifier (max_depth)
    - RandomForestClassifier (n_estimators, max_depth)
    
    Las métricas de evaluación se guardan en un CSV para análisis posterior.
    """
    return Pipeline(
        [
            node(
                func=train_classification_models,
                inputs=["X_train_clf", "y_train_clf", "params:model_options"],
                outputs="trained_classification_models_dict",
                name="train_classification_models_node",
                tags=["classification", "model_training", "grid_search"],
            ),
            node(
                func=evaluate_classification_models,
                inputs=["trained_classification_models_dict", "X_test_clf", "y_test_clf"],
                outputs=["classification_metrics", "best_model_confusion_matrix"],
                name="evaluate_classification_models_node",
                tags=["classification", "model_evaluation", "metrics"],
            ),
        ]
    )
