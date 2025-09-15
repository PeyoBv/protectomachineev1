"""Complete Data Processing pipeline for the spaceflights tutorial"""

"""Init file for data_processing pipeline."""

from .pipeline import create_pipeline


def register_pipelines():
    return {
        "__default__": create_pipeline()
    }
