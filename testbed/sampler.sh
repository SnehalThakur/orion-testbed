#!/usr/bin/env bash
# Host sampler for the runner: every 5 s one CSV line (time, load, raw /proc/stat cpu counters incl. steal,
# MemAvailable, root disk free); every 60 s a docker stats snapshot. Read-only; stopped by the workflow.
OUT="${OUT:-out}"
mkdir -p "$OUT"
echo "t_unix,load1,user,nice,system,idle,iowait,irq,softirq,steal,mem_avail_kb,disk_free_kb" > "$OUT/host_samples.csv"
i=0
while true; do
  read -r _ u n s id io irq sirq st _ < /proc/stat
  ma=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  df_kb=$(df -k --output=avail / | tail -1 | tr -d ' ')
  echo "$(date +%s),$(cut -d' ' -f1 /proc/loadavg),$u,$n,$s,$id,$io,$irq,$sirq,$st,$ma,$df_kb" >> "$OUT/host_samples.csv"
  if [ $((i % 12)) -eq 0 ]; then
    { echo "## $(date -u +%FT%TZ)"; docker stats --no-stream --format '{{.Name}} {{.CPUPerc}} {{.MemUsage}}'; } >> "$OUT/docker_stats.txt" 2>&1
  fi
  i=$((i + 1))
  sleep 5
done
