# Kubernetes Networking Lab: Wine Cultivar Classifier on GKE

A modified version of **Lab 5: Configuring Networking** from the
[raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps) course labs
(`Labs/GCP_Labs/Kubernetes/Kubernetes_Labs/Lab 5-Configuring Networking`).

The original lab deploys a "sum calculator" frontend and backend to cover
cluster networking, service discovery, load balancing and network policies.
This version keeps those four topics but deploys a machine learning app: a
random forest that predicts a wine's grape cultivar from its chemical analysis,
with a dashboard that shows which backend pod answered each request.

## What I changed

| Area | Original lab | This version |
| --- | --- | --- |
| Backend app | FastAPI `/add` endpoint that sums two numbers | FastAPI ML service: random forest trained on the UCI Wine dataset, with `/predict`, `/info`, `/sample`, `/whoami` and `/health` endpoints |
| Model training | None | `train.py` runs during `docker build`, so the trained model is baked into the image and every replica serves the same model |
| Frontend | Static page with two number inputs | Dashboard: 13-feature input form, sample loader, class probabilities, feature importances and a live load-balancing visualization |
| Service discovery | Browser calls the backend's hard-coded external IP (index.html had to be edited and rebuilt after every deploy) | nginx reverse-proxies `/api/*` to the backend Service by its cluster DNS name, configured with environment variables in `deployment.yaml` |
| Backend exposure | Backend Service was `type: LoadBalancer` (public IP) | Backend Service is `type: ClusterIP`; only the frontend is public |
| Load balancing | Not observable | Downward API injects pod name, pod IP and node into each backend pod; the dashboard sends 30 requests and shows how they spread across replicas |
| Network policies | One example policy whose labels (`app: backend`), namespace (`default`) and port (`80`) didn't match the deployed app, and which would have blocked the browser's direct calls | Default-deny ingress for the namespace, plus two allow rules that match the real labels and container port. Works because all backend traffic now comes from frontend pods |
| Health checks | None | Startup, readiness and liveness probes on both deployments |
| Images | `python:3.10`, root user, `.dockerignore` misnamed with a leading space | `python:3.11-slim`, non-root user, pinned dependencies, working `.dockerignore` |
| Local testing | None | `docker-compose.yml` runs the full stack locally |
| Setup docs | Assumed a cluster from an earlier lab and a prebuilt image | Step-by-step GKE Autopilot setup, notes on building `amd64` images from an Apple Silicon Mac, and cleanup commands |

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|HTTP :80| LB[frontend-app-service<br/>LoadBalancer]
    subgraph mlops namespace
        LB --> F1[frontend pod<br/>nginx]
        LB --> F2[frontend pod<br/>nginx]
        F1 -->|/api/* proxied by DNS name| S[backend-app-service<br/>ClusterIP]
        F2 --> S
        S --> B1[backend pod<br/>FastAPI + model]
        S --> B2[backend pod]
        S --> B3[backend pod]
    end
```

The browser only ever talks to the frontend. nginx forwards `/api/...`
requests to `backend-app-service.mlops.svc.cluster.local`, and kube-proxy
spreads them across the three backend pods.

## Repository structure

```
.
├── backend/
│   ├── main.py               # FastAPI app
│   ├── train.py              # trains the model at image build time
│   ├── requirements.txt
│   ├── Dockerfile
│   └── kubernetes/
│       ├── namespace.yaml
│       ├── deployment.yaml   # 3 replicas, Downward API, probes
│       └── service.yaml      # ClusterIP
├── frontend/
│   ├── index.html            # dashboard
│   ├── default.conf.template # nginx reverse-proxy config
│   ├── Dockerfile
│   └── kubernetes/
│       ├── deployment.yaml   # 2 replicas, backend DNS name via env vars
│       └── service.yaml      # LoadBalancer
├── network-policies/
│   ├── 01-default-deny-ingress.yaml
│   ├── 02-allow-frontend-http.yaml
│   └── 03-allow-backend-from-frontend.yaml
└── docker-compose.yml        # local test
```

## Prerequisites

- A Google Cloud account with a billing account (course education credits or
  the free trial both work)
- The [gcloud CLI](https://cloud.google.com/sdk/docs/install) and `kubectl`
- Docker Desktop and a Docker Hub account (only needed to rebuild the images)

## Setup A: Create the GKE cluster

Set a few variables first so the commands below can be copied as-is. The
project ID must be unique across Google Cloud; add a number if it's taken.

```bash
export PROJECT_ID=kirtan-mlops-lab5
export REGION=us-east1
export CLUSTER=mlops-lab5
```

Create a project and link it to your billing account (find the account ID
with `gcloud billing accounts list`):

```bash
gcloud projects create $PROJECT_ID --name="MLOps Lab 5"
gcloud billing projects link $PROJECT_ID --billing-account=<BILLING_ACCOUNT_ID>
gcloud config set project $PROJECT_ID
```

Enable the Kubernetes Engine API and create an Autopilot cluster. Autopilot
manages the nodes for you and enforces network policies out of the box
(Dataplane V2), which section 4 relies on. Creation takes 5–10 minutes.

```bash
gcloud services enable container.googleapis.com
gcloud container clusters create-auto $CLUSTER --location $REGION
```

Connect `kubectl` to the cluster:

```bash
gcloud components install gke-gcloud-auth-plugin
gcloud container clusters get-credentials $CLUSTER --location $REGION
kubectl config current-context   # should print gke_<project>_<region>_<cluster>
```

## Setup B: Build and push the images (optional)

The images used by the manifests are already published on Docker Hub as
`kirtan101/wine-backend:v1` and `kirtan101/wine-frontend:v1`, so you can skip
this step unless you change the code. To publish your own, replace `kirtan101`
with your Docker Hub username here and in both `deployment.yaml` files.

GKE nodes run on `amd64`, so build for that platform even on an Apple
Silicon Mac:

```bash
docker login

docker buildx build --platform linux/amd64 \
  -t kirtan101/wine-backend:v1 --push ./backend

docker buildx build --platform linux/amd64 \
  -t kirtan101/wine-frontend:v1 --push ./frontend
```

Check that both images were pushed for the right platform (look for
`Platform: linux/amd64`):

```bash
docker buildx imagetools inspect kirtan101/wine-backend:v1
docker buildx imagetools inspect kirtan101/wine-frontend:v1
```

**Optional local test:** `docker compose up --build`, then open
http://localhost:8080.

## 1. Cluster networking

Every pod gets its own IP address, and pods can reach each other directly
across nodes without NAT.

```bash
kubectl apply -f backend/kubernetes/namespace.yaml
kubectl apply -f backend/kubernetes/deployment.yaml
kubectl get pods -n mlops -w        # wait for 3/3 pods to be 1/1 Running, then Ctrl+C
kubectl get pods -n mlops -o wide
```

On Autopilot the first pods can take a few minutes while GKE adds nodes.

The `IP` and `NODE` columns show each backend pod's address and which node it
runs on. Call one pod directly by its IP from a temporary pod:

```bash
kubectl run nettest -n mlops --rm -it --restart=Never --image=busybox:1.36 \
  -- wget -qO- -T 3 http://<POD_IP>:8080/whoami
```

The response includes the pod name, pod IP and node, injected by the
Downward API.

## 2. Service discovery

Pod IPs change when pods restart, so clients use a Service instead. The
backend Service is `ClusterIP`, so it has a stable internal address and a DNS
name but no public IP.

```bash
kubectl apply -f backend/kubernetes/service.yaml
kubectl get svc -n mlops

# Resolve the Service's DNS name from inside the cluster
kubectl run dnstest -n mlops --rm -it --restart=Never --image=busybox:1.36 \
  -- nslookup backend-app-service.mlops.svc.cluster.local

# Call the backend through the Service
kubectl run nettest -n mlops --rm -it --restart=Never --image=busybox:1.36 \
  -- wget -qO- -T 3 http://backend-app-service/whoami
```

The frontend uses the same DNS name. `frontend/kubernetes/deployment.yaml`
sets `BACKEND_HOST=backend-app-service.mlops.svc.cluster.local`, and nginx
proxies `/api/*` there. No IP addresses are hard-coded anywhere.

Deploy the backend Service before the frontend: nginx looks up the backend's
name when it starts.

## 3. Load balancing

Two layers of load balancing are involved:

- **External:** the frontend's `LoadBalancer` Service gets a Google Cloud
  load balancer with a public IP that spreads traffic across frontend pods.
- **Internal:** the backend's `ClusterIP` Service spreads requests from nginx
  across backend pods.

```bash
kubectl apply -f frontend/kubernetes/deployment.yaml
kubectl apply -f frontend/kubernetes/service.yaml
kubectl get svc frontend-app-service -n mlops --watch   # wait for EXTERNAL-IP
```

Open `http://<EXTERNAL-IP>` in a browser. Load a sample, classify it, then
choose **Send 30 requests** to watch requests spread across the backend pods.

From the terminal:

```bash
for i in $(seq 1 30); do
  curl -s http://<EXTERNAL-IP>/api/whoami | grep -o '"pod":"[^"]*"'
done | sort | uniq -c
```

Scale the backend and run the test again to see new pods join:

```bash
kubectl scale deployment backend-app -n mlops --replicas=5
```

## 4. Network policies

Without policies, any pod in the cluster can call the backend. These three
policies lock it down so only the frontend can reach the backend.

First, check that your cluster enforces policies (otherwise they're accepted
but silently ignored):

```bash
gcloud container clusters describe $CLUSTER --location $REGION \
  --format="value(networkConfig.datapathProvider,networkPolicy.enabled)"
```

`ADVANCED_DATAPATH` (Dataplane V2) or `True` means policies are enforced. The
Autopilot cluster from Setup A uses Dataplane V2, so it's already on. If you
use a Standard cluster without either, enable enforcement:

```bash
gcloud container clusters update $CLUSTER --location $REGION \
  --update-addons=NetworkPolicy=ENABLED
gcloud container clusters update $CLUSTER --location $REGION \
  --enable-network-policy
```

**Before** applying the policies, a random pod can reach the backend:

```bash
kubectl run nettest -n mlops --rm -it --restart=Never --image=busybox:1.36 \
  -- wget -qO- -T 3 http://backend-app-service/whoami
```

Apply the policies:

```bash
kubectl apply -f network-policies/
kubectl get networkpolicy -n mlops
```

**After:**

```bash
# A random pod is now blocked (times out)
kubectl run nettest -n mlops --rm -it --restart=Never --image=busybox:1.36 \
  -- wget -qO- -T 3 http://backend-app-service/whoami

# A frontend pod is still allowed
kubectl exec -n mlops deploy/frontend-app \
  -- wget -qO- -T 3 http://backend-app-service/whoami
```

The dashboard keeps working, because all backend traffic comes from frontend
pods. Note that `03-allow-backend-from-frontend.yaml` allows port `8080`, the
container port, not the Service port `80`: network policies apply to traffic
arriving at the pod.

## Cleanup

The cluster and load balancer cost money for every hour they run, so remove
them when you're done.

Delete the app (this also removes the load balancer):

```bash
kubectl delete namespace mlops
```

Delete the cluster:

```bash
gcloud container clusters delete $CLUSTER --location $REGION
```

Or delete the whole project, which removes everything in it:

```bash
gcloud projects delete $PROJECT_ID
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Pods show `exec format error` or `CrashLoopBackOff` right away | The image was built for `arm64`. Rebuild with `--platform linux/amd64` and push again |
| Frontend logs show `host not found in upstream` | The backend Service didn't exist when nginx started. Apply `backend/kubernetes/service.yaml`, then `kubectl rollout restart deployment frontend-app -n mlops` |
| Dashboard says it can't reach the backend | Check `kubectl get pods,svc -n mlops`; backend pods must be `Ready` |
| Random pod can still reach the backend after applying policies | Network policy enforcement is off; see section 4 |
| `Kubernetes Engine API has not been used in project ...` | Run `gcloud services enable container.googleapis.com` for the project in `gcloud config get-value project` |
| `kubectl` says `current-context is not set` or can't connect | Run the `get-credentials` command from Setup A |
| Pods stay `Pending` for a few minutes | Normal on Autopilot while GKE adds nodes; check `kubectl describe pod <name> -n mlops` if it lasts over 10 minutes |

## About the model

The UCI Wine dataset has 178 wines from three cultivars grown in the same
region of Italy, each described by 13 chemical measurements. The random
forest is trained on 75% of the data and tested on the remaining 25%.
Accuracy on this test set is very high because the classes separate cleanly;
the point of this lab is the networking around the model rather than the
model itself.

## Credits

Based on Lab 5 (Configuring Networking) from the MLOps course labs by
[Ramin Mohammadi](https://github.com/raminmohammadi/MLOps), Northeastern
University.
