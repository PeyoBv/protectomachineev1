from kedro.pipeline import Node, Pipeline, node

from .nodes import (
    prepare_classification_target,
    train_classification_model,
    evaluate_classification_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Pipeline de clasificación para predecir host_is_superhost"""
    return Pipeline(
        [
            node(
                func=prepare_classification_target,
                inputs=["model_input_table", "params:model_options"],
                outputs=["X_train_clf", "X_test_clf", "y_train_clf", "y_test_clf"],
                name="prepare_classification_target_node",
            ),
            node(
                func=train_classification_model,
                inputs=["X_train_clf", "y_train_clf", "params:model_options"],
                outputs="superhost_classifier",
                name="train_classification_model_node",
            ),
            node(
                func=evaluate_classification_model,
                inputs=["superhost_classifier", "X_test_clf", "y_test_clf"],
                outputs=None,
                name="evaluate_classification_model_node",
            ),
        ]
    )
