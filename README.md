# Homelab MLOps

End-to-end MLOps pipeline on Kubernetes — from training to a monitored
production endpoint. Built as a homelab project to demonstrate the full
lifecycle of a model, not just the model itself: experiment tracking,
artifact storage, model registry, containerized serving, and observability.

Runs on minikube locally and is designed to move onto a real homelab
Kubernetes cluster unchanged.

## Architecture

```
                       ┌─────────────┐
                       │   train.py  │  (K8s Job)
                       └──────┬──────┘
                              │ logs params/metrics/model
                              ▼
                       ┌─────────────┐        ┌─────────┐
                       │   MLflow    │◄──────►│  MinIO  │  (S3-compatible
                       │  tracking + │        │artifacts │   artifact store)
                       │  registry   │        └─────────┘
                       └──────┬──────┘
                              │ models:/iris-classifier/Production
                              ▼
                       ┌─────────────┐
                       │  FastAPI    │  (Deployment, 2 replicas)
                       │  inference  │──── /metrics ───┐
                       └──────┬──────┘                 ▼
                              │                  ┌─────────────┐
                         /predict               │  Prometheus  │
                              │                  └──────┬──────┘
                              ▼                         ▼
                        client / curl            ┌─────────────┐
                                                  │   Grafana   │
                                                  └─────────────┘

Offline: monitoring/drift_report.py compares production request payloads
against the training reference set using Evidently AI.

Qdrant is deployed alongside as a vector DB for future embedding-based
features (e.g. similarity search, RAG) — not yet wired into the pipeline.
```

## Stack

| Concern               | Tool                          |
|------------------------|-------------------------------|
| Experiment tracking    | MLflow                        |
| Model registry          | MLflow Model Registry         |
| Artifact storage        | MinIO (S3-compatible)         |
| Model serving            | FastAPI + Uvicorn              |
| Data/model monitoring    | Evidently AI                  |
| Metrics & dashboards     | Prometheus + Grafana           |
| Vector DB (future use)  | Qdrant                        |
| Orchestration             | Kubernetes (minikube → homelab) |
| Packaging                | Helm + raw manifests           |
| Ingress                   | nginx-ingress                 |

## What this demonstrates

- **Infra as code**: every component (MLflow, MinIO, Qdrant, serving,
  monitoring) is deployed declaratively via Helm values or K8s manifests —
  nothing is clicked into existence.
- **Full model lifecycle**: a model is trained, tracked, registered,
  promoted to `Production`, served over a REST API, and observed — the
  same path a model would take in a real MLOps setup, just at homelab
  scale.
- **Separation of concerns**: training (`pipelines/`), serving (`serving/`),
  and monitoring (`monitoring/`) are independent, independently
  containerized components that only share the MLflow registry and S3
  artifact store as contracts.
- **Observability built in, not bolted on**: the serving API exposes
  Prometheus metrics from day one; Grafana dashboard and Evidently drift
  reports are part of the repo, not an afterthought.

## Structure

```
├── helm/                  # Helm values for third-party charts
│   ├── mlflow/
│   ├── minio/
│   └── qdrant/
├── manifests/             # Raw K8s manifests
│   ├── namespace.yaml
│   ├── secrets.yaml.example
│   └── serving/
│       ├── deployment.yaml    # FastAPI inference Deployment+Service+Ingress
│       └── train-job.yaml     # one-shot training Job
├── pipelines/              # Training code
│   ├── preprocess.py
│   ├── train.py
│   └── Dockerfile
├── serving/                 # Inference API
│   ├── app.py
│   └── Dockerfile
├── monitoring/
│   ├── prometheus/servicemonitor.yaml
│   ├── grafana/model-serving-dashboard.json
│   └── drift_report.py
└── notebooks/               # Exploration
```

## Getting started

### Prerequisites
- minikube, kubectl, helm
- Docker (to build the train/serving images)

### 1. Start minikube and enable ingress
```bash
minikube start --cpus=4 --memory=8192
minikube addons enable ingress
```

### 2. Create namespace and secrets
```bash
kubectl apply -f manifests/namespace.yaml
cp manifests/secrets.yaml.example manifests/secrets.yaml   # fill in real passwords
kubectl apply -f manifests/secrets.yaml
```

### 3. Deploy MinIO, MLflow, Qdrant
```bash
helm upgrade --install minio -f helm/minio/values.yaml oci://registry-1.docker.io/bitnamicharts/minio -n mlops
helm upgrade --install mlflow -f helm/mlflow/values.yaml community-charts/mlflow -n mlops
helm upgrade --install qdrant -f helm/qdrant/values.yaml qdrant/qdrant -n mlops
```

Add the hostnames to `/etc/hosts` pointing at `minikube ip`:
```
<minikube-ip>  minio.mlops.local minio-console.mlops.local mlflow.mlops.local qdrant.mlops.local serving.mlops.local
```

### 4. Build and load the training image, then train
```bash
docker build -t mlops-train:latest pipelines/
minikube image load mlops-train:latest
kubectl apply -f manifests/serving/train-job.yaml
kubectl logs -n mlops job/train-iris-classifier -f
```

Check the run in MLflow at `http://mlflow.mlops.local`, then promote the
registered model version to `Production` (via UI or `MlflowClient`).

### 5. Build and deploy the serving API
```bash
docker build -t mlops-serving:latest serving/
minikube image load mlops-serving:latest
kubectl apply -f manifests/serving/deployment.yaml
```

```bash
curl -X POST http://serving.mlops.local/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### 6. Monitoring
If `kube-prometheus-stack` is installed in the cluster:
```bash
kubectl apply -f monitoring/prometheus/servicemonitor.yaml
```
Import `monitoring/grafana/model-serving-dashboard.json` into Grafana.

To check for data drift against a batch of recent production requests:
```bash
pip install -r monitoring/requirements.txt
python monitoring/drift_report.py --current production_requests.csv --output drift_report.html
```

## Status / next steps
- [ ] Wire ZenML for pipeline orchestration (currently a plain K8s Job)
- [ ] Use Qdrant for embedding-based similarity search on top of the
      registry (currently deployed but unused)
- [ ] Automate model promotion (`None → Staging → Production`) via CI
- [ ] Push training/serving images to a registry instead of
      `minikube image load`
