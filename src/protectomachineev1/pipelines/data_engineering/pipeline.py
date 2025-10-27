"""
Pipeline de ingeniería de datos para proyecto Airbnb Seattle
"""

from kedro.pipeline import Node, Pipeline

from .nodes import (
    validate_and_clean_listings,
    validate_and_clean_reviews,
    validate_and_clean_calendar,
    create_data_quality_report
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        Node(
            func=validate_and_clean_listings,
            inputs="listings",
            outputs="listings_validated",
            name="validate_listings_node",
        ),
        Node(
            func=validate_and_clean_reviews,
            inputs="reviews",
            outputs="reviews_validated",
            name="validate_reviews_node",
        ),
        Node(
            func=validate_and_clean_calendar,
            inputs="calendar",
            outputs="calendar_validated",
            name="validate_calendar_node",
        ),
        Node(
            func=create_data_quality_report,
            inputs=["listings_validated", "reviews_validated", "calendar_validated"],
            outputs=None,
            name="data_quality_report_node",
        ),
    ])
