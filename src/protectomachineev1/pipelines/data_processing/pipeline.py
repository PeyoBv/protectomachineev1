from kedro.pipeline import Node, Pipeline

from .nodes import create_model_input_table, preprocess_listings, process_reviews


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=preprocess_listings,
                inputs="listings_validated",
                outputs="listings_cleaned",
                name="preprocess_listings_node",
            ),
            Node(
                func=process_reviews,
                inputs="reviews_validated",
                outputs="reviews_processed",
                name="process_reviews_node",
            ),
            Node(
                func=create_model_input_table,
                inputs=["listings_cleaned", "reviews_processed"],
                outputs="model_input_table",
                name="create_model_input_table_node",
            ),
        ]
    )
