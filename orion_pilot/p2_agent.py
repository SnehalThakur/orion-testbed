"""LLM agent baseline for Paper 2 (plan sections 19 to 22). Standard library only: runs on the laptop.

For each valid study episode of a session archive, the agent sees an operator's view of the evidence at the
decision time (about 60 s after the alert) and chooses, for each deadline H in 135, 240 and 480 s, when to
run the runbook action: at 60 s, at a later time T (run only if the service has not recovered by then), or
never. Its choices are scored by testbed/p2_analyze.py with the same estimator as every other policy.

The view is built from the scrubbed snapshot (orion_pilot/p2_scrub.py) and the probe rounds before the
decision. It holds: failing probe targets in the last 3 rounds, workloads, pods, services without ready
endpoints, recent events and short log tails. It never holds the fault type, the drawn duration, or any
trace of how the fault was injected (tested). Zero-shot: no times measured in this study are given.

    python -m orion_pilot.p2_agent run runs_p2 --model qwen2.5:7b --out agents/qwen25_7b.jsonl
    python -m orion_pilot.p2_agent export agents/qwen25_7b.jsonl agents/qwen3_8b.jsonl > agents.json

On GitHub-hosted runners (CPU only), .github/workflows/agents_cpu.yml runs one archive per job.
Safe on a laptop: one call at a time, a pause between calls, and a GPU temperature guard (nvidia-smi):
no call starts at or above --max-temp; it waits until the GPU is at or below --resume-temp. Each finished
episode is appended to the output file at once, so a stopped run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from orion_pilot.p2_scrub import leaks, scrub

HS = (135, 240, 480)
CHOICES = ["act_60", "act_120", "act_180", "act_240", "act_300", "act_360", "act_420", "never"]
# an action at or after a deadline cannot help meet it, so each deadline offers only the earlier times
ALLOWED = {h: [c for c in CHOICES if c == "never" or int(c.split("_")[1]) < h] for h in HS}
FALLBACK = 60                                   # pre-registered: an invalid answer counts as acting at 60 s
SEED = 20261217
MAX_LOG_LINES, MAX_LINE, MAX_EVENTS = 4, 160, 20

SYSTEM = (
    "You are the on-call site reliability engineer for Bank of Anthos, a banking web application running on "
    "Kubernetes in namespace boa. An alert fired at t = 0 s because the health probes started failing. It is now "
    "about 60 s after the alert. You decide when to run the runbook action for this alert. You may run it now (at "
    "60 s), schedule it for a later time T (it then runs at T only if the service has not recovered by then), or "
    "never run it. The goal is that the service is healthy again by the deadline. Every action has a cost (risk of "
    "disruption and on-call work), so do not act if waiting would still meet the deadline. After the action, the "
    "service needs some time to become healthy again. Answer only with the JSON object asked for.")


def _failing(code: str) -> bool:
    c = str(code).strip()
    return not c.startswith("200") or "body" in c


def render(r: dict) -> str:
    """Operator's view of one episode record at its decision time."""
    feats = r.get("features") or {}
    t_dec = feats.get("t") or 60.0
    targets = list(((r.get("summary") or {}).get("failing_rounds_per_target") or {}).keys())
    rounds = [s for s in r.get("samples", []) if s[0] <= t_dec][-3:]
    failing = [t for i, t in enumerate(targets) if any(_failing(s[2][i]) for s in rounds if i < len(s[2]))]
    sc = scrub(r["snapshot"], r["t0_wall"])
    objs = sc["objects"]
    L = [f"Time since alert: {t_dec:.0f} s.",
         f"Health probe targets failing in the last {len(rounds)} rounds: " + (", ".join(failing) or "none"),
         "Runbook action for this alert: kubectl " + " ".join(r["spec"]["action"]), "", "Workloads (ready/desired):"]
    for it in objs:
        if it["kind"] in ("Deployment", "StatefulSet"):
            st, sp = it.get("status") or {}, it.get("spec") or {}
            L.append(f"  {it['kind'].lower()}/{it['metadata']['name']}: {st.get('readyReplicas') or 0}/{sp.get('replicas')}")
    L += ["", "Pods (name, phase, ready, restarts, state):"]
    for it in objs:
        if it["kind"] != "Pod":
            continue
        st = it.get("status") or {}
        conds = {c["type"]: c["status"] for c in st.get("conditions", [])}
        states = []
        for cs in st.get("containerStatuses") or []:
            w = (cs.get("state") or {}).get("waiting") or {}
            lt = (cs.get("lastState") or {}).get("terminated") or {}
            s = cs["name"] + (f" waiting:{w.get('reason')}" if w else "") + \
                (f" last-terminated:{lt.get('reason')}(exit {lt.get('exitCode')})" if lt else "")
            states.append(s)
        rs = sum(cs.get("restartCount") or 0 for cs in st.get("containerStatuses") or [])
        L.append(f"  {it['metadata']['name']}: {st.get('phase')}, ready={conds.get('Ready')}, restarts={rs}, " + "; ".join(states))
    ready_eps = {}
    for it in objs:
        if it["kind"] == "EndpointSlice":
            svc = (it["metadata"].get("labels") or {}).get("kubernetes.io/service-name")
            n = sum(1 for e in it.get("endpoints") or [] if (e.get("conditions") or {}).get("ready"))
            ready_eps[svc] = ready_eps.get(svc, 0) + n
    none = sorted(it["metadata"]["name"] for it in objs if it["kind"] == "Service" and ready_eps.get(it["metadata"]["name"], 0) == 0
                  and (it.get("spec") or {}).get("selector"))
    L += ["", "Services with no ready endpoint: " + (", ".join(none) or "none"), "", "Recent events (newest last):"]
    for e in sorted(sc["events"], key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "")[-MAX_EVENTS:]:
        io_ = e.get("involvedObject") or {}
        L.append(f"  {e.get('type')} {e.get('reason')} {io_.get('kind')}/{io_.get('name')} x{e.get('count') or 1}: "
                 f"{(e.get('message') or '')[:MAX_LINE]}")
    L += ["", f"Container logs (last {MAX_LOG_LINES} lines each):"]
    for k, txt in sorted(sc["logs"].items()):
        lines = [l[:MAX_LINE] for l in (txt or "").splitlines() if l.strip()][-MAX_LOG_LINES:]
        if lines:
            L.append(f"  [{k}]")
            L += [f"    {l}" for l in lines]
    return "\n".join(L)


def user_prompt(view: str) -> str:
    opts = "\n".join(f"  deadline {h} s: " + ", ".join(ALLOWED[h]) for h in HS)
    return (view + "\n\nFor each deadline H (seconds after the alert), choose one option:\n" + opts +
            "\nact_T means run the runbook action at T seconds, only if the service has not recovered by then; "
            "act_60 means now; never means do not run it.\n"
            'Answer as JSON: {"135": choice, "240": choice, "480": choice, "reason": "one or two sentences"}')


SCHEMA = {"type": "object", "properties": {**{str(h): {"type": "string", "enum": ALLOWED[h]} for h in HS},
                                           "reason": {"type": "string"}},
          "required": [str(h) for h in HS] + ["reason"]}


def parse(text: str) -> tuple[dict, bool]:
    """Model text -> ({"135": t or None, ...}, valid). Invalid answers fall back to acting at 60 s."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
        out = {}
        for h in HS:
            c = str(obj[str(h)]).strip().lower()
            if c not in ALLOWED[h]:
                raise ValueError(c)
            out[str(h)] = None if c == "never" else int(c.split("_")[1])
        return out, True
    except Exception:
        return {str(h): FALLBACK for h in HS}, False


def gpu_temp() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def wait_cool(max_temp: int, resume_temp: int, log=print) -> int | None:
    t = gpu_temp()
    if t is not None and t >= max_temp:
        log(f"GPU at {t} C: waiting to cool to {resume_temp} C")
        while t is not None and t > resume_temp:
            time.sleep(15)
            t = gpu_temp()
    return t


def host_cpu() -> str:
    """CPU model of the machine that ran the call (answers can differ between CPU types)."""
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def server_info(url: str, model: str, timeout: int = 20) -> dict:
    """Ollama version and the exact model digest, recorded with every answer so a rerun can check it used the
    same weights. Failures are recorded as None, never raised."""
    info = {"ollama_version": None, "model_digest": None}
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/version", timeout=timeout) as resp:
            info["ollama_version"] = json.loads(resp.read()).get("version")
    except Exception:
        pass
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as resp:
            for m in json.loads(resp.read()).get("models") or []:
                if m.get("name") == model or m.get("model") == model:
                    info["model_digest"] = m.get("digest")
                    break
    except Exception:
        pass
    return info


def call(url: str, model: str, system: str, user: str, think: bool | None, num_ctx: int, timeout: int,
         fresh: bool = True, num_thread: int | None = None) -> dict:
    """One chat call. fresh: unload the model afterwards (keep_alive 0), so no prompt cache carries over and
    every call is computed from scratch, independent of episode order."""
    body = {"model": model, "stream": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": SEED, "num_ctx": num_ctx}}
    if num_thread:
        body["options"]["num_thread"] = num_thread
    if fresh:
        body["keep_alive"] = 0
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


OBSERVED_TO_S = 590.0   # same rule as testbed/p2_analyze.ascertained (observation to at least T_MAX - 10 s)


def agent_eligible(r: dict) -> bool:
    """The agents answer every study episode the analysis keeps: valid ones, and ones whose reset failed only
    after the outcome was observed to the end (p2_analyze.ascertained). The decision snapshot must exist."""
    if r.get("role") != "study" or not (r.get("snapshot") or {}).get("items"):
        return False
    if r.get("valid"):
        return True
    end = r.get("observe_end_s")
    return r.get("invalid_reason") == "reset_failed" and end is not None and end >= OBSERVED_TO_S


def episodes(folder: Path, only: str | None = None):
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip())
    if only and only not in sums:
        raise SystemExit(f"{only} is not listed in {folder / 'SHA256SUMS.txt'}")
    for name, digest in sorted(sums.items()):
        if only and name != only:
            continue
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in sorted(z.namelist()):
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                r = json.loads(z.read(n).decode("utf-8"))
                if agent_eligible(r):
                    yield r


def run(a) -> int:
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["episode_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    n = 0
    k, of = (int(x) for x in a.part.split("/"))
    if not 1 <= k <= of:
        raise SystemExit(f"--part {a.part}: expected k/n with 1 <= k <= n")
    info = server_info(a.url, a.model)
    for i, r in enumerate(episodes(Path(a.folder), a.zip)):
        if i % of != k - 1:                      # this job's share of the archive (episode order is fixed)
            continue
        if r["episode_id"] in done:
            continue
        if a.limit and n >= a.limit:
            break
        view = render(r)
        if leaks({"objects": [], "events": [], "logs": {"view": view}}):
            raise SystemExit(f"leak in the view of {r['episode_id']}: stopping")
        prompt = user_prompt(view)
        t_before = wait_cool(a.max_temp, a.resume_temp)
        t0 = time.time()
        try:
            resp = call(a.url, a.model, SYSTEM, prompt, a.think, a.num_ctx, a.timeout, not a.reuse, a.num_thread)
            text, err = (resp.get("message") or {}).get("content", ""), None
        except Exception as e:                    # recorded, not retried: the episode counts as invalid
            resp, text, err = {}, "", f"{type(e).__name__}: {e}"
        choice, valid = parse(text)
        truncated = (resp.get("prompt_eval_count") or 0) >= a.num_ctx - 256   # Ollama cuts long prompts silently
        # prompt + output past the context window: the server shifts the context and the prompt is partly lost
        overflow = (resp.get("prompt_eval_count") or 0) + (resp.get("eval_count") or 0) >= a.num_ctx - 32
        if truncated or overflow:
            choice, valid = {str(h): FALLBACK for h in HS}, False
        rec = {"episode_id": r["episode_id"], "model": a.model, "valid": valid, "choice": choice, "error": err,
               "truncated": truncated, "overflow": overflow, "cpu": host_cpu(),
               "thinking": (resp.get("message") or {}).get("thinking"),
               "response": text, "seconds": round(time.time() - t0, 2), "gpu_temp_before": t_before,
               "gpu_temp_after": gpu_temp(), "prompt_tokens": resp.get("prompt_eval_count"),
               "output_tokens": resp.get("eval_count"), "prompt_chars": len(prompt),
               "prompt_sha256": hashlib.sha256((SYSTEM + "\n" + prompt).encode()).hexdigest(), "seed": SEED,
               "num_ctx": a.num_ctx, "think": a.think, "archive": a.zip, "part": a.part, "fresh": not a.reuse,
               "num_thread": a.num_thread, "load_seconds": round((resp.get("load_duration") or 0) / 1e9, 2),
               "prompt_eval_seconds": round((resp.get("prompt_eval_duration") or 0) / 1e9, 2), **info}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        n += 1
        print(f"{r['episode_id']} {a.model} valid={valid} {rec['seconds']} s, prompt {rec['prompt_tokens']} tokens, "
              f"GPU {t_before}->{rec['gpu_temp_after']} C: {choice}", flush=True)
        time.sleep(a.pause)
    return 0


DECISION_S = 60                                 # the snapshot the agent reads is taken at about 60 s
MENU = (60, 120, 180, 240, 300, 360, 420)


def executable(choice: dict, seconds: float | None) -> dict:
    """What could actually run, given the time the model took to answer: an answer ready at DECISION_S + seconds
    cannot act earlier than that, so the chosen time moves to the first menu time not before it; past the last
    menu time, or at or past the deadline, it becomes never. Unknown latency leaves the choice unchanged."""
    if seconds is None:
        return dict(choice)
    ready = DECISION_S + float(seconds)
    out = {}
    for h, t in choice.items():
        if t is None:
            out[h] = None
            continue
        t2 = next((m for m in MENU if m >= max(float(t), ready)), None)
        out[h] = None if t2 is None or t2 >= int(h) else t2
    return out


def export(paths: list) -> dict:
    """agents.json for testbed/p2_analyze.py. Per model two policies: "<model>" (what the model recommended, as
    if it answered at once) and "<model>@exec" (what could have run, given its measured answer time on the
    runner, see executable()). The analysis adds "+guard" to each, so the guard's share is visible."""
    out = {}
    for p in paths:
        for l in Path(p).read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                out.setdefault(rec["model"], {})[rec["episode_id"]] = rec["choice"]
                out.setdefault(rec["model"] + "@exec", {})[rec["episode_id"]] = executable(rec["choice"],
                                                                                          rec.get("seconds"))
    return out


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("folder")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://localhost:11434")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--zip", default=None, help="only this archive (a name listed in SHA256SUMS.txt)")
    r.add_argument("--part", default="1/1", help="k/n: only every n-th episode, starting with the k-th")
    r.add_argument("--pause", type=float, default=5.0)
    r.add_argument("--max-temp", type=int, default=80)
    r.add_argument("--resume-temp", type=int, default=70)
    r.add_argument("--num-ctx", type=int, default=6144)
    r.add_argument("--timeout", type=int, default=600)
    r.add_argument("--think", choices=["true", "false"], default=None)
    r.add_argument("--num-thread", type=int, default=None, help="CPU threads for the model (Ollama default if unset)")
    r.add_argument("--reuse", action="store_true", help="keep the model loaded between calls (prompt cache on)")
    v = sub.add_parser("view")
    v.add_argument("folder")
    v.add_argument("--limit", type=int, default=1)
    e = sub.add_parser("export")
    e.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        a.think = None if a.think is None else a.think == "true"
        return run(a)
    if a.cmd == "view":
        for i, rr in enumerate(episodes(Path(a.folder))):
            if i >= a.limit:
                break
            print(f"===== {rr['episode_id']}\n" + SYSTEM + "\n\n" + user_prompt(render(rr)))
        return 0
    print(json.dumps(export(a.paths), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
