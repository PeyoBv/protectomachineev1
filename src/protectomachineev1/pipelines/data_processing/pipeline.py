from kedro.pipeline import Node, Pipeline

from .nodes import create_model_input_table, preprocess_listings


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=preprocess_listings,
                inputs="listings",
                outputs="preprocessed_listings",
                name="preprocess_listings_node",
            ),
            Node(
                func=create_model_input_table,
                inputs=["preprocessed_listings", "reviews"],
                outputs="model_input_table",
                name="create_model_input_table_node",
            ),
        ]
    )
