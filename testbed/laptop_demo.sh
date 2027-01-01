#!/usr/bin/env bash
# ORION live demo on a laptop: WSL2 Ubuntu + Docker Desktop, no GitHub Actions, no tunnel (new file, 1 Jan 2027).
# The same system as the workflow "ORION console live": kind cluster, DeathStarBench Social Network, Chaos Mesh,
# Ollama 0.40.22 with qwen2.5:7b, ORION's loop (testbed/console_live.py) and the console (orion_console).
# It changes no existing file. A showcase, not data.
#
#   bash testbed/laptop_demo.sh check     what the laptop has (CPU, memory, disk, Docker, Python, Ollama, cluster)
#   bash testbed/laptop_demo.sh model     copy qwen2.5:7b from the Windows Ollama folder into WSL (no download)
#   bash testbed/laptop_demo.sh ollama    start Ollama 0.40.22 in WSL on 127.0.0.1:11435 with that copy
#   bash testbed/laptop_demo.sh setup     build the cluster once (needs internet: tools, images, chart)
#   bash testbed/laptop_demo.sh console   start only the console (http://127.0.0.1:18888), to look at the cluster
#   bash testbed/laptop_demo.sh run       console + the five incidents (about 55 min); offline once set up
#   bash testbed/laptop_demo.sh stop      stop the console and the WSL Ollama this script started
#
# The cluster is named orion-demo (ORION_DEMO_CLUSTER), because a stopped cluster named orion-p0 from earlier work is
# kept on this laptop. setup runs a copy of testbed/ whose versions.env differs only in CLUSTER_NAME, and puts the
# laptop's previous kubectl context back afterwards. testbed/console_laptop.py points ORION's cluster check at it.
#
# Nothing here stops Docker containers or clusters other than the console and Ollama processes it started itself.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export PATH="$ROOT/bin:$PATH"
export ORION_DEMO_CLUSTER="${ORION_DEMO_CLUSTER:-orion-demo}"
CLUSTER="$ORION_DEMO_CLUSTER"
export ORION_KUBE_CONTEXT="kind-$CLUSTER"
PROTOCOL="protocol_e2e.yaml"
OLLAMA_PORT=11435
OLLAMA_URL="http://127.0.0.1:$OLLAMA_PORT"
MODELS_WSL="$HOME/.ollama-orion/models"
WIN_MODELS="${WIN_OLLAMA_MODELS:-}"
STATE="$ROOT/out_laptop/.pids"
PORT="${CONSOLE_PORT:-18888}"   # 8080 is often taken on Windows (it was, by an EDB Postgres service)
mkdir -p "$ROOT/out_laptop" "$STATE"

say() { printf '\n== %s\n' "$*"; }
have_cluster() { local c; c=$(kind get clusters 2>/dev/null || true); grep -qx "$CLUSTER" <<< "$c"; }

win_models_dir() {
  if [ -n "$WIN_MODELS" ]; then echo "$WIN_MODELS"; return; fi
  for d in /mnt/c/Users/*/.ollama/models; do
    [ -d "$d/manifests/registry.ollama.ai/library/qwen2.5" ] && { echo "$d"; return; }
  done
  echo ""
}

cmd_check() {
  say "CPU and memory seen by WSL (Docker Desktop shares this limit)"
  nproc; free -g | head -2
  say "disk free in the WSL home"
  df -h "$HOME" | tail -1
  say "Ubuntu and Python"
  (lsb_release -ds 2>/dev/null || head -1 /etc/os-release); python3 --version
  say "Docker (Docker Desktop, WSL integration)"
  docker version --format 'client {{.Client.Version}}, server {{.Server.Version}}' 2>&1 | head -2 || true
  say "Ollama in WSL"
  if command -v ollama >/dev/null; then ollama --version 2>&1 | tail -1; else echo "not installed in WSL"; fi
  curl -s "$OLLAMA_URL/api/version" && echo " (running on $OLLAMA_PORT)" || echo "not running on $OLLAMA_PORT"
  say "Windows Ollama models folder"
  local w; w=$(win_models_dir); echo "${w:-not found (set WIN_OLLAMA_MODELS=/mnt/c/Users/<you>/.ollama/models)}"
  say "kind cluster $CLUSTER"
  if command -v kind >/dev/null && have_cluster; then
    kubectl --context "$ORION_KUBE_CONTEXT" get pods -n sn --no-headers 2>/dev/null \
      | awk '{n++; if ($3=="Running") r++} END {printf "%d pods in sn, %d Running\n", n, r}'
  else
    echo "not built yet (run: bash testbed/laptop_demo.sh setup)"
  fi
}

cmd_model() {
  local w; w=$(win_models_dir)
  [ -n "$w" ] || { echo "Windows Ollama models folder not found; set WIN_OLLAMA_MODELS"; exit 2; }
  python3 - "$w" "$MODELS_WSL" <<'PY'
import json, shutil, sys, hashlib
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rel = Path("manifests/registry.ollama.ai/library/qwen2.5/7b")
man = src / rel
if not man.exists():
    sys.exit(f"no qwen2.5:7b manifest at {man}")
m = json.loads(man.read_text())
layers = [m["config"]] + m["layers"]
(dst / "blobs").mkdir(parents=True, exist_ok=True)
for L in layers:
    name = L["digest"].replace(":", "-")
    s, d = src / "blobs" / name, dst / "blobs" / name
    if d.exists() and d.stat().st_size == L["size"]:
        print("have", name[:19], L["size"]); continue
    print("copy", name[:19], L["size"], flush=True)
    shutil.copyfile(s, d)
    h = hashlib.sha256()
    with open(d, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if "sha256-" + h.hexdigest() != name:
        d.unlink(); sys.exit(f"checksum mismatch on {name}")
(dst / rel).parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(man, dst / rel)
print("qwen2.5:7b copied and checked into", dst)
PY
}

cmd_ollama() {
  if curl -s "$OLLAMA_URL/api/version" >/dev/null; then echo "Ollama already running on $OLLAMA_PORT"; return; fi
  command -v ollama >/dev/null || { echo "install first: curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.22 sh"; exit 2; }
  OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT" OLLAMA_MODELS="$MODELS_WSL" OLLAMA_NOPRUNE=1 \
    nohup ollama serve > "$ROOT/out_laptop/ollama.log" 2>&1 &
  echo $! > "$STATE/ollama.pid"
  for _ in $(seq 1 30); do curl -s "$OLLAMA_URL/api/version" >/dev/null && break; sleep 1; done
  curl -s "$OLLAMA_URL/api/version"; echo
  python3 - "$OLLAMA_URL" <<'PY'
import json, sys, urllib.request
r = json.load(urllib.request.urlopen(sys.argv[1] + "/api/tags"))
for m in r.get("models", []):
    print(m["name"], m["digest"])
PY
}

cmd_setup() {
  if command -v kind >/dev/null && have_cluster; then
    echo "cluster $CLUSTER already exists; nothing to do"; return
  fi
  [ -e dsb-src ] && { echo "dsb-src/ exists from an earlier try: remove it first (rm -rf dsb-src)"; exit 2; }
  local copy prev
  copy="$ROOT/out_laptop/testbed_$CLUSTER"
  rm -rf "$copy"; cp -R testbed "$copy"
  sed -i "s/^CLUSTER_NAME=.*/CLUSTER_NAME=$CLUSTER/" "$copy/versions.env"
  diff testbed/versions.env "$copy/versions.env" || true
  prev=$(kubectl config current-context 2>/dev/null || true)
  OUT="$ROOT/out_laptop/setup" bash "$copy/setup_sn.sh" || { [ -n "$prev" ] && kubectl config use-context "$prev"; exit 1; }
  if [ -n "$prev" ]; then kubectl config use-context "$prev" >/dev/null && echo "kubectl default context put back to $prev"; fi
}

start_console() {   # $1 = OUT folder
  local out="$1"
  mkdir -p "$out/console"
  if curl -s "http://127.0.0.1:$PORT/api/version" >/dev/null; then echo "a console is already on port $PORT (bash testbed/laptop_demo.sh stop)"; exit 2; fi
  nohup python -m orion_console serve --live --db "$out/console/console.db" \
    --hooks-file "$out/console/orion_events.jsonl" --showcase-json "$out/e2e_showcase/showcase.json" \
    --gate gate_e2e.json --protocol "$PROTOCOL" --source "laptop $(hostname)" \
    --host 127.0.0.1 --port "$PORT" > "$out/console/server.log" 2>&1 &
  echo $! > "$STATE/console.pid"
  for _ in $(seq 1 30); do curl -s "http://127.0.0.1:$PORT/api/version" >/dev/null && break; sleep 1; done
  curl -s "http://127.0.0.1:$PORT/api/version" >/dev/null || { cat "$out/console/server.log"; exit 1; }
  printf '\n==================================================\n  ORION console: http://127.0.0.1:%s\n  (open it in the Windows browser)\n==================================================\n\n' "$PORT"
}

cmd_console() {
  start_console "$ROOT/out_laptop/console_only_$(date +%Y%m%d_%H%M%S)"
}

cmd_run() {
  curl -s "$OLLAMA_URL/api/version" >/dev/null || { echo "start Ollama first: bash testbed/laptop_demo.sh ollama"; exit 2; }
  have_cluster || { echo "build the cluster first: bash testbed/laptop_demo.sh setup"; exit 2; }
  local out
  out="$ROOT/out_laptop/run_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out"
  start_console "$out"
  echo "incidents start after the start checks (about 1 min); five incidents take about 55 min"
  OUT="$out" python testbed/console_laptop.py --protocol "$PROTOCOL" --ollama "$OLLAMA_URL" 2>&1 | tee "$out/showcase_console.txt"
  echo
  echo "incidents done. The console stays open at http://127.0.0.1:$PORT until: bash testbed/laptop_demo.sh stop"
  echo "this run is stored in $out (console/console.db)"
}

cmd_stop() {
  for p in console ollama; do
    if [ -f "$STATE/$p.pid" ]; then kill "$(cat "$STATE/$p.pid")" 2>/dev/null && echo "stopped $p" || true; rm -f "$STATE/$p.pid"; fi
  done
}

case "${1:-}" in
  check) cmd_check ;; model) cmd_model ;; ollama) cmd_ollama ;; setup) cmd_setup ;;
  console) cmd_console ;; run) cmd_run ;; stop) cmd_stop ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
