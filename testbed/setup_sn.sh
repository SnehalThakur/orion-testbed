#!/usr/bin/env bash
# Study 2: build the testbed on a fresh GitHub runner. DRAFT, 27 Dec 2026.
# Same cluster as Study 1 (testbed/setup.sh: kind single node, the same pinned kind, node image, kubectl,
# helm and Chaos Mesh, the same probe image), with DeathStarBench Social Network at a pinned commit in
# namespace sn instead of Bank of Anthos. The recorded deviations are applied by testbed/sn_manifests.py
# before the first apply. Every step writes what it did to $OUT. A failed step stops the script (set -e).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/versions.env"
source "$HERE/versions_sn.env"
OUT="${OUT:-out}"
NS="$SN_NAMESPACE"
mkdir -p "$OUT" bin
export PATH="$PWD/bin:$PATH"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/setup.log"; }
mark() { echo "$1 $(date -u +%s)" >> "$OUT/setup_times.txt"; }

mark start
log "1/9 tools: kind $KIND_VERSION, kubectl $KUBECTL_VERSION, helm $HELM_VERSION (checksums verified)"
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

log "2/9 DeathStarBench $DSB_COMMIT (socialNetwork only)"
git clone -q --filter=blob:none --no-checkout "$DSB_REPO" dsb-src
git -C dsb-src sparse-checkout set socialNetwork
git -C dsb-src checkout -q "$DSB_COMMIT"
git -C dsb-src log -1 --format='%H %cd' > "$OUT/dsb_commit.txt"
SN="$PWD/dsb-src/socialNetwork"
mark dsb

log "3/9 kind cluster $CLUSTER_NAME with $KIND_NODE_IMAGE; $SN mounted read-only at /dsb (deviation D2)"
cat > kind-sn.yaml <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: $SN
        containerPath: /dsb
        readOnly: true
EOF
cp kind-sn.yaml "$OUT/"
kind create cluster --name "$CLUSTER_NAME" --image "$KIND_NODE_IMAGE" --config kind-sn.yaml --wait 300s 2>&1 | tee -a "$OUT/setup.log"
docker inspect "${CLUSTER_NAME}-control-plane" --format '{{.Config.Image}}' > "$OUT/node_image.txt"
kubectl config use-context "kind-$CLUSTER_NAME"
kubectl get deploy -n kube-system coredns -o jsonpath='coredns replicas={.spec.replicas}{"\n"}' > "$OUT/coredns_replicas.txt"
mark cluster

log "4/9 render the chart (tracing off, D1) and apply the recorded deviations (testbed/sn_manifests.py)"
helm template sn "$SN/helm-chart/socialnetwork" -n "$NS" --set global.jaeger.disabled=true > "$OUT/sn_rendered.yaml"
PINS=""
[ -s "$HERE/sn_image_pins.txt" ] && PINS="--images $HERE/sn_image_pins.txt"
python "$HERE/sn_manifests.py" "$OUT/sn_rendered.yaml" "$OUT/sn_patched.yaml" $PINS | tee "$OUT/manifest_changes.txt"
mark deviations
kubectl create namespace "$NS"
kubectl apply -n "$NS" -f "$OUT/sn_patched.yaml"
mark sn_applied

log "5/9 wait for Social Network, at most 15 min"
SN_RC=0
for r in $(kubectl get deploy -n "$NS" -o name); do
  kubectl rollout status -n "$NS" "$r" --timeout=900s || { SN_RC=1; log "not ready: $r"; }
done
kubectl get pods -n "$NS" -o wide > "$OUT/pods_sn_after_rollout.txt"
kubectl describe pods -n "$NS" > "$OUT/pods_sn_describe_after_rollout.txt"
kubectl get events -n "$NS" --sort-by=.lastTimestamp > "$OUT/events_sn_after_rollout.txt"
kubectl get pods -n "$NS" -o jsonpath='{range .items[*]}{.metadata.name}{" "}{range .status.containerStatuses[*]}{.image}{" "}{.imageID}{" "}{end}{"\n"}{end}' > "$OUT/sn_image_ids.txt"
kubectl describe node > "$OUT/node_describe_after_sn.txt"
if [ "$SN_RC" -ne 0 ]; then log "Social Network did not become ready"; exit 3; fi
mark sn_ready

log "6/9 social graph $SN_GRAPH (upstream scripts/init_social_graph.py, unchanged) and seed posts"
pip install -q "aiohttp==$AIOHTTP_VERSION"
kubectl port-forward -n "$NS" svc/nginx-thrift 18080:8080 > "$OUT/port_forward.log" 2>&1 &
PF=$!
sleep 5
( cd "$SN" && python scripts/init_social_graph.py --graph "$SN_GRAPH" --ip 127.0.0.1 --port 18080 --limit 20 ) \
  2>&1 | tail -n 40 | tee "$OUT/init_social_graph.txt"
NUSERS=$(head -n 1 "$SN/datasets/social-graph/$SN_GRAPH/$SN_GRAPH.nodes")
python "$HERE/sn_seed_posts.py" http://127.0.0.1:18080 "$NUSERS" 2>&1 | tee "$OUT/seed_posts.txt"
kill "$PF" 2>/dev/null || true
if grep -q "Failed" "$OUT/init_social_graph.txt"; then log "social graph init reported failures"; exit 4; fi
mark graph_ready

log "7/9 Chaos Mesh chart $CHAOS_MESH_CHART_VERSION (containerd, 1 controller, no dashboard, no DNS server)"
helm repo add chaos-mesh https://charts.chaos-mesh.org >/dev/null
helm install chaos-mesh chaos-mesh/chaos-mesh -n chaos-mesh --create-namespace --version "$CHAOS_MESH_CHART_VERSION" \
  --set chaosDaemon.runtime=containerd --set chaosDaemon.socketPath=/run/containerd/containerd.sock \
  --set controllerManager.replicaCount=1 --set dashboard.create=false --set dnsServer.create=false \
  --wait --timeout 10m 2>&1 | tee -a "$OUT/setup.log"
helm list -A > "$OUT/helm_list.txt"
mark chaos_ready

log "8/9 load generator (testbed/sn_loadgen.yaml, image $PROBE_IMAGE)"
sed "s|__PROBE_IMAGE__|$PROBE_IMAGE|" "$HERE/sn_loadgen.yaml" > "$OUT/sn_loadgen_applied.yaml"
kubectl apply -n "$NS" -f "$OUT/sn_loadgen_applied.yaml"
kubectl rollout status -n "$NS" deployment/loadgenerator --timeout=300s
mark load_ready

log "9/9 probe pod sli-probe ($PROBE_IMAGE)"
kubectl run sli-probe -n "$NS" --image="$PROBE_IMAGE" --command -- sleep infinity
kubectl wait -n "$NS" --for=condition=Ready pod/sli-probe --timeout=300s
mark probe_ready

kubectl get pods -A -o wide > "$OUT/pods_all_after_setup.txt"
kubectl describe node > "$OUT/node_describe_after_setup.txt"
log "setup done"
