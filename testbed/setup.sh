#!/usr/bin/env bash
# Build the ORION testbed on a fresh Linux machine (GitHub Actions runner), the same way as on the laptop:
# kind single node, Bank of Anthos db35fea in namespace boa with the two recorded deviations,
# Chaos Mesh 2.8.7 with the recorded values, and the pinned curl probe pod.
# Every step writes what it did to $OUT. A failed step stops the script (set -e).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/versions.env"
OUT="${OUT:-out}"
mkdir -p "$OUT" bin
export PATH="$PWD/bin:$PATH"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/setup.log"; }
mark() { echo "$1 $(date -u +%s)" >> "$OUT/setup_times.txt"; }

mark start
log "1/7 tools: kind $KIND_VERSION, kubectl $KUBECTL_VERSION, helm $HELM_VERSION (checksums verified)"
curl -fsSLo bin/kind "https://github.com/kubernetes-sigs/kind/releases/download/${KIND_VERSION}/kind-linux-amd64"
echo "$(curl -fsSL "https://github.com/kubernetes-sigs/kind/releases/download/${KIND_VERSION}/kind-linux-amd64.sha256sum" | cut -d' ' -f1)  bin/kind" | sha256sum -c -
curl -fsSLo bin/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl"
echo "$(curl -fsSL "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl.sha256")  bin/kubectl" | sha256sum -c -
curl -fsSLo /tmp/helm.tgz "https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz"
echo "$(curl -fsSL "https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz.sha256sum" | cut -d' ' -f1)  /tmp/helm.tgz" | sha256sum -c -
tar -xzf /tmp/helm.tgz -C /tmp && mv /tmp/linux-amd64/helm bin/helm
chmod +x bin/kind bin/kubectl bin/helm
{ kind version; kubectl version --client; helm version; docker version --format 'docker server {{.Server.Version}}'; } > "$OUT/tool_versions.txt" 2>&1
mark tools

log "2/7 kind cluster $CLUSTER_NAME with $KIND_NODE_IMAGE"
kind create cluster --name "$CLUSTER_NAME" --image "$KIND_NODE_IMAGE" --wait 300s 2>&1 | tee -a "$OUT/setup.log"
docker image inspect "$KIND_NODE_IMAGE" --format '{{json .RepoDigests}}' > "$OUT/node_image_digest.json"
kubectl config use-context "kind-$CLUSTER_NAME"
if [ -n "${COREDNS_REPLICAS:-}" ] && [ "$COREDNS_REPLICAS" != "2" ]; then
  # G0 diagnostic option only (frees 100m of CPU requests per replica removed); recorded, never silent
  log "G0 option: coredns replicas set to $COREDNS_REPLICAS (kind default 2)"
  kubectl scale -n kube-system deployment/coredns --replicas="$COREDNS_REPLICAS"
  kubectl rollout status -n kube-system deployment/coredns --timeout=120s
fi
kubectl get deploy -n kube-system coredns -o jsonpath='coredns replicas={.spec.replicas}{"\n"}' > "$OUT/coredns_replicas.txt"
mark cluster

log "3/7 Bank of Anthos $BOA_COMMIT into namespace boa"
git clone -q --filter=blob:none --no-checkout "$BOA_REPO" boa-src
git -C boa-src checkout -q "$BOA_COMMIT"
git -C boa-src log -1 --format='%H %cd' > "$OUT/boa_commit.txt"
log "4/7 recorded deviations written into the manifests before the first apply (one rollout only)"
python "$HERE/patch_manifests.py" boa-src/kubernetes-manifests | tee "$OUT/manifest_changes.txt"
mark deviations
kubectl create namespace boa
kubectl apply -n boa -f boa-src/extras/jwt/jwt-secret.yaml
kubectl apply -n boa -f boa-src/kubernetes-manifests
mark boa_applied

log "5/7 wait for Bank of Anthos (deployments and statefulsets), at most 15 min"
BOA_RC=0
for r in statefulset/accounts-db statefulset/ledger-db $(kubectl get deploy -n boa -o name); do
  kubectl rollout status -n boa "$r" --timeout=900s || { BOA_RC=1; log "not ready: $r"; }
done
kubectl get pods -n boa -o wide > "$OUT/pods_boa_after_rollout.txt"
kubectl get rs -n boa -o wide > "$OUT/replicasets_boa_after_rollout.txt"
kubectl describe pods -n boa > "$OUT/pods_boa_describe_after_rollout.txt"
kubectl get events -n boa --sort-by=.lastTimestamp > "$OUT/events_boa_after_rollout.txt"
for d in balancereader ledgerwriter transactionhistory userservice contacts frontend; do
  kubectl get deploy -n boa "$d" -o jsonpath='{.metadata.name} gen={.metadata.generation} env={.spec.template.spec.containers[0].env[*].name} cpu_limit={.spec.template.spec.containers[0].resources.limits.cpu}{"\n"}'
done > "$OUT/deviations_check.txt"
save_logs() {   # container logs of every boa pod, current and previous (crashed) container
  mkdir -p "$OUT/logs_$1"
  for p in $(kubectl get pods -n boa -o name); do
    n=${p#pod/}
    kubectl logs -n boa "$n" --all-containers --tail=300 > "$OUT/logs_$1/$n.log" 2>&1 || true
    kubectl logs -n boa "$n" --all-containers --previous --tail=300 > "$OUT/logs_$1/$n.previous.log" 2>&1 || true
  done
}
save_logs after_rollout
kubectl describe node > "$OUT/node_describe_after_boa.txt"
mark boa_ready

log "6/7 Chaos Mesh chart $CHAOS_MESH_CHART_VERSION (containerd, 1 controller, no dashboard, no DNS server)"
helm repo add chaos-mesh https://charts.chaos-mesh.org >/dev/null
helm install chaos-mesh chaos-mesh/chaos-mesh -n chaos-mesh --create-namespace --version "$CHAOS_MESH_CHART_VERSION" \
  --set chaosDaemon.runtime=containerd --set chaosDaemon.socketPath=/run/containerd/containerd.sock \
  --set controllerManager.replicaCount=1 --set dashboard.create=false --set dnsServer.create=false \
  --wait --timeout 10m 2>&1 | tee -a "$OUT/setup.log"
helm list -A > "$OUT/helm_list.txt"
mark chaos_ready

log "7/7 probe pod sli-probe ($PROBE_IMAGE)"
kubectl run sli-probe -n boa --image="$PROBE_IMAGE" --command -- sleep infinity
kubectl wait -n boa --for=condition=Ready pod/sli-probe --timeout=300s
mark probe_ready

kubectl get pods -A -o wide > "$OUT/pods_all_after_setup.txt"
kubectl describe node > "$OUT/node_describe_after_setup.txt"
if [ "$BOA_RC" -ne 0 ]; then log "WARNING: a Bank of Anthos rollout did not finish in time (see pods_boa_after_rollout.txt)"; exit 3; fi
log "setup done"
