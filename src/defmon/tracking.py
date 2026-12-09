"""Local MLflow tracking inside mlruns/ (SQLite store; MLflow 3 no longer accepts the plain file store).

Browse with: mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

import mlflow

from defmon.paths import ROOT

MLRUNS = ROOT / "mlruns"


def start(experiment: str) -> None:
    """Point MLflow at mlruns/ and select (or create) the experiment."""
    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (MLRUNS / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(MLRUNS / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
