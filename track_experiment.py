"""Log verified model choices and evaluation results locally to MLflow."""
from pathlib import Path
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE","true")
import mlflow
from transit_core import BENCHMARK, read_registry
def main():
    report=read_registry()["report"]
    mlflow.set_tracking_uri((Path(__file__).parent/"mlruns").resolve().as_uri())
    mlflow.set_experiment("TransitAI-independent-holdout")
    with mlflow.start_run(run_name="three-station-2025-confirmation"):
        mlflow.log_param("snapshot_sha256",report["snapshot_sha256"])
        mlflow.log_param("selection_protocol",report["selection"])
        mlflow.log_metrics({k:float(v) for k,v in report["aggregate"].items()})
        mlflow.log_artifact(str(BENCHMARK))
        for station,r in report["stations"].items():
            with mlflow.start_run(run_name=f"station-{station}",nested=True):
                mlflow.log_params({"station":station,"selected":r["selected"],"test_start":r["test_start"]})
                mlflow.log_metrics({f"validation_{k}_mae":v for k,v in r["validation_mae"].items()})
                for model,summary in r["test"].items():
                    mlflow.log_metrics({f"test_{model}_{h}h_{k}":v for h,scores in summary.items() for k,v in scores.items() if v is not None})
                mlflow.log_metric("interval_coverage",r["interval"]["holdout_coverage"])
        print("MLflow run:",mlflow.active_run().info.run_id)
if __name__=="__main__": main()
