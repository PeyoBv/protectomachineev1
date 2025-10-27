"""Project pipelines."""

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    # Encontrar automáticamente todos los pipelines
    pipelines = find_pipelines()
    
    # Pipeline por defecto ejecuta todos en secuencia
    pipelines["__default__"] = sum(pipelines.values())
    
    # Pipeline completo de machine learning (regresión + clasificación avanzada)
    if "data_science" in pipelines and "ds_classification" in pipelines:
        pipelines["ml_complete"] = pipelines["data_science"] + pipelines["ds_classification"]
    
    # Pipeline de preparación de datos (engineering + processing)
    if "data_engineering" in pipelines and "data_processing" in pipelines:
        pipelines["data_preparation"] = (
            pipelines["data_engineering"] + 
            pipelines["data_processing"]
        )
    
    # Pipeline solo de clasificación (simple + avanzada)
    if "classification" in pipelines and "ds_classification" in pipelines:
        pipelines["all_classification"] = pipelines["classification"] + pipelines["ds_classification"]
    
    # Pipeline end-to-end: preparación + modelos + reportes
    pipeline_list = ["data_engineering", "data_processing", "data_science", "ds_classification"]
    if all(p in pipelines for p in pipeline_list):
        if "reporting" in pipelines:
            pipelines["full_pipeline"] = sum([pipelines[p] for p in pipeline_list]) + pipelines["reporting"]
        else:
            pipelines["full_pipeline"] = sum([pipelines[p] for p in pipeline_list])
    
    return pipelines
