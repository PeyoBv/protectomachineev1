from kedro.pipeline import Node, Pipeline

from .nodes import (
    create_price_distribution_plot,
    create_neighborhood_analysis_plot,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Pipeline de reporting para proyecto Airbnb Seattle"""
    return Pipeline(
        [
            Node(
                func=create_price_distribution_plot,
                inputs="listings_cleaned",
                outputs="price_distribution_plot",
                name="create_price_distribution_plot_node",
            ),
            Node(
                func=create_neighborhood_analysis_plot,
                inputs="listings_cleaned",
                outputs="neighborhood_analysis_plot",
                name="create_neighborhood_analysis_plot_node",
            ),
        ]
    )
