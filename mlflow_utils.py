import mlflow
import os

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get(
    "EXPERIMENT_NAME",
    "LLM-Benchmarking",
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


def log_model_run(model_name, metrics, params=None, artifact_path=None):
    """Log a single model's benchmark results as one MLflow run.

    Args:
        model_name: Name of the model (used as run name).
        metrics: dict of metric name -> value.
        params: dict of param name -> value (optional).
        artifact_path: path to a local folder to upload as artifacts (optional).
    """
    with mlflow.start_run(run_name=model_name):
        if params:
            mlflow.log_params(params)

        mlflow.log_metrics(metrics)

        if artifact_path and os.path.isdir(artifact_path):
            mlflow.log_artifacts(artifact_path)

    return mlflow.active_run().info.run_id