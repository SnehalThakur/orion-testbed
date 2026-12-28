"""End-to-end ORION demonstration on DeathStarBench Social Network (descriptive; no hypothesis). DRAFT, 28 Dec 2026.

One incident = one injected fault, handled live by the whole loop, with no help from the fault label:

  L1 detect     the health probe of Study 2 (every 2 s); the alert fires at the third bad round in a row
  L2 diagnose   at the alert, a cluster snapshot is taken and scrubbed (p2_snapshot, p2_scrub, as the studies)
  L3 propose    an LLM (qwen2.5:7b, the studies' digest) reads a compact view of that evidence and names the
                faulty component and one runbook action from a fixed menu, or escalates. The call runs in the
                background while probing goes on, so no probe round is lost
  L4 guard      the action runs only if it is on the menu (restarts of stateless deployments only; restarting a
                database would lose its data) and if the deployment it restarts appears in the evidence
                (not ready, restarting, without endpoints, or named in a shown log line or event). Else escalate
  L5 timing     the gate frozen from Study 2 (testbed/e2e_fit_gate.py) gives the wait W for the symptom at the
                deadline H; the action is planned for max(W, the time the proposal arrived)
  L6 act        at that time, only if the service is still failing (D1 of the studies)
  L7 verify     at H, if the service has not recovered, the incident is escalated (no further automatic action)
  L8 learn      not run: each incident is stored in the studies' record format, for a later refit

Outcomes use the studies' rule (p2_episode.summarise). What is NOT the same as the studies: the action is the
LLM's, not the fault type's runbook entry; and its time depends on when the proposal arrived. The clock starts at
the injection, as in the studies (a real system knows only the first failing probe; see the protocol).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from pathlib import Path

from . import p2_episode as E, p2_snapshot, s2_sn
from .p2_scrub import scrub, symptom_of
from .runner import kubectl

MODEL, MODEL_DIGEST = "qwen2.5:7b", "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
SEED = 20261217                          # the studies' agent seed
STATELESS = ["compose-post-service", "home-timeline-service", "media-service", "nginx-thrift", "post-storage-service",
             "social-graph-service", "text-service", "unique-id-service", "url-shorten-service", "user-mention-service",
             "user-service", "user-timeline-service"]
MENU = [f"restart deployment/{d}" for d in STATELESS] + ["escalate"]
MAX_EVENTS, MAX_LOGS, MAX_LOG_LINES, MAX_LINE = 8, 6, 3, 140
ERRORISH = re.compile(r"error|fail|timed? ?out|exception|refused|unavailable|could not|cannot", re.I)

SYSTEM = (
    "You are the on-call site reliability engineer for DeathStarBench Social Network, a social media web application "
    "running on Kubernetes in namespace sn. An alert just fired because the health probes are failing. From the "
    "evidence, name the component that is most likely at fault and choose one action from the runbook menu. Only "
    "restarts of stateless deployments are allowed; if none of them is likely to help, or the evidence is unclear, "
    "choose escalate. Answer only with the JSON object asked for.")
SCHEMA = {"type": "object", "properties": {"component": {"type": "string"},
                                           "action": {"type": "string", "enum": MENU},
                                           "reason": {"type": "string"}},
          "required": ["component", "action", "reason"]}


# ---------------------------------------------------------------- L2: the compact view

def view(scrubbed: dict, failing: list, t_alert: float) -> tuple[str, set]:
    """Compact operator's view, and the set of deployment names the evidence shows (for the L4 guard)."""
    objs = scrubbed["objects"]
    seen = set()
    L = [f"Alert fired {t_alert:.0f} s after the incident began.",
         "Health probe targets failing: " + (", ".join(failing) or "none"), "", "Workloads not fully ready:"]
    n0 = len(L)
    for it in objs:
        if it["kind"] == "Deployment":
            st, sp = it.get("status") or {}, it.get("spec") or {}
            if (st.get("readyReplicas") or 0) < (sp.get("replicas") or 0):
                L.append(f"  deployment/{it['metadata']['name']}: {st.get('readyReplicas') or 0}/{sp.get('replicas')}")
                seen.add(it["metadata"]["name"])
    if len(L) == n0:
        L.append("  none")
    L += ["", "Pods not ready or restarted:"]
    n0 = len(L)
    for it in objs:
        if it["kind"] != "Pod":
            continue
        st = it.get("status") or {}
        conds = {c["type"]: c["status"] for c in st.get("conditions", [])}
        rs = sum(cs.get("restartCount") or 0 for cs in st.get("containerStatuses") or [])
        if conds.get("Ready") == "True" and rs == 0:
            continue
        app = (it["metadata"].get("labels") or {}).get("app", "")
        seen.add(app)
        states = []
        for cs in st.get("containerStatuses") or []:
            w = (cs.get("state") or {}).get("waiting") or {}
            lt = (cs.get("lastState") or {}).get("terminated") or {}
            states.append((f"waiting:{w.get('reason')}" if w else "") + (f" last:{lt.get('reason')}" if lt else ""))
        L.append(f"  {it['metadata']['name']} (app {app}): ready={conds.get('Ready')}, restarts={rs} {' '.join(states)}".rstrip())
    if len(L) == n0:
        L.append("  none")
    ready_eps = {}
    for it in objs:
        if it["kind"] == "EndpointSlice":
            svc = (it["metadata"].get("labels") or {}).get("kubernetes.io/service-name")
            ready_eps[svc] = ready_eps.get(svc, 0) + sum(1 for e in it.get("endpoints") or []
                                                         if (e.get("conditions") or {}).get("ready"))
    none = sorted(it["metadata"]["name"] for it in objs if it["kind"] == "Service"
                  and ready_eps.get(it["metadata"]["name"], 0) == 0 and (it.get("spec") or {}).get("selector"))
    seen.update(none)
    L += ["", "Services with no ready endpoint: " + (", ".join(none) or "none"), "", "Recent warning events:"]
    ev = [e for e in scrubbed["events"] if e.get("type") == "Warning"]
    ev = sorted(ev, key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "")[-MAX_EVENTS:]
    for e in ev:
        io_ = e.get("involvedObject") or {}
        L.append(f"  {e.get('reason')} {io_.get('kind')}/{io_.get('name')}: {(e.get('message') or '')[:MAX_LINE]}")
    if not ev:
        L.append("  none")
    L += ["", "Log lines that report errors (newest last):"]
    shown = 0
    for k, txt in sorted(scrubbed["logs"].items()):
        lines = [l[:MAX_LINE] for l in (txt or "").splitlines() if l.strip() and ERRORISH.search(l)][-MAX_LOG_LINES:]
        if lines and shown < MAX_LOGS:
            shown += 1
            L.append(f"  [{k}]")
            L += [f"    {l}" for l in lines]
    if not shown:
        L.append("  none")
    text = "\n".join(L)
    for d in STATELESS + [s for s in ("post-storage-mongodb",)]:
        if d in text:
            seen.add(d)
    return text, seen


def user_prompt(text: str) -> str:
    return (text + "\n\nRunbook menu (choose exactly one):\n" + "\n".join(f"  {m}" for m in MENU) +
            '\nAnswer as JSON: {"component": "<name>", "action": "<one menu item>", "reason": "one or two sentences"}')


def parse(text: str) -> tuple[dict | None, bool]:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    try:
        obj = json.loads(m.group(0))
        if obj["action"] not in MENU:
            raise ValueError(obj["action"])
        return {"component": str(obj["component"]), "action": obj["action"], "reason": str(obj.get("reason", ""))}, True
    except Exception:
        return None, False


def guard(proposal: dict | None, seen: set) -> tuple[str | None, str]:
    """L4. Returns (deployment to restart or None, reason)."""
    if proposal is None:
        return None, "invalid answer"
    if proposal["action"] == "escalate":
        return None, "proposer escalated"
    dep = proposal["action"].split("/", 1)[1]
    if dep not in STATELESS:
        return None, "not on the menu"
    if dep not in seen:
        return None, "the deployment does not appear in the evidence"
    return dep, "passed"


# ---------------------------------------------------------------- L3: the background call

class Proposer:
    def __init__(self, url: str, text: str, num_thread: int, timeout: int, dry: bool):
        self.result, self.t_wall_done = None, None
        self._t = threading.Thread(target=self._go, args=(url, text, num_thread, timeout, dry), daemon=True)
        self._t.start()

    def _go(self, url, text, num_thread, timeout, dry):
        t = time.time()
        if dry:
            self.result = {"valid": False, "response": "", "seconds": 0.0, "error": "dry"}
        else:
            body = {"model": MODEL, "stream": False, "format": SCHEMA, "keep_alive": "30m",
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(text)}],
                    "options": {"temperature": 0, "seed": SEED, "num_ctx": 6144, "num_thread": num_thread}}
            import urllib.request
            try:
                req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    out = json.loads(resp.read())
                txt = (out.get("message") or {}).get("content", "")
                prop, ok = parse(txt)
                self.result = {"valid": ok, "proposal": prop, "response": txt, "prompt_tokens": out.get("prompt_eval_count"),
                               "output_tokens": out.get("eval_count"), "error": None}
            except Exception as e:                                # a timeout or a refused call: escalate
                self.result = {"valid": False, "proposal": None, "response": "", "error": repr(e)[:300]}
        self.result["seconds"] = round(time.time() - t, 2)
        self.t_wall_done = time.time()

    def done(self) -> bool:
        return not self._t.is_alive()


# ---------------------------------------------------------------- the frozen gate

def gate_wait(gate: dict, symptom: str, h: int) -> int | None:
    """The frozen gate's wait for a symptom at deadline h; a symptom it never saw gets 60 s (the analysis rule)."""
    ch = gate["choice"].get(symptom)
    return 60 if ch is None else ch[str(h)]


# ---------------------------------------------------------------- one incident

def run_incident(cfg: dict, inc: dict, gate: dict, url: str, num_thread: int, dry: bool = False) -> dict:
    s2_sn.install()
    spec = cfg["runs"][inc["run"]]
    ns, tm, sl = cfg["namespace"], cfg["timing"], cfg["sli"]
    H = int(cfg["e2e"]["deadline_s"])
    exp, k = sl["expected_codes"], tm["debounce_k"]
    names = [x if isinstance(x, str) else x["url"] for x in sl["targets"]]
    rec = {**inc, "protocol_version": cfg["protocol_version"], "events": [], "samples": [], "action_taken": False,
           "started_wall": time.time(), "deadline_s": H, "loop": {},
           "runbook_action": spec["action"]}         # the injected type's runbook entry: for scoring only, never shown

    def event(name, **kw):
        rec["events"].append({"wall": time.time(), "event": name, **kw})

    golden = {} if dry else json.loads((s2_sn.golden_dir(cfg) / "golden.json").read_text())
    st = {"deploy_diff": [], "service_diff": []} if dry else s2_sn.check(cfg, golden)
    if st["deploy_diff"] or st["service_diff"]:
        rr = s2_sn.reset(cfg, dry)
        event("pre_reset", ok=rr["ok"])
        if not rr["ok"]:
            rec.update(valid=False, invalid_reason="start_reset_failed", stop_session=True)
            return rec
    clean_since, bad_run, deadline = time.time(), 0, time.time() + 300        # 30 s clean baseline, as the studies
    while not dry and time.time() - clean_since < tm["baseline_s"]:
        if time.time() > deadline:
            rec.update(valid=False, invalid_reason="no_clean_baseline")
            rec["reset"] = s2_sn.reset(cfg, dry)
            return rec
        ok, _ = s2_sn.probe_round(cfg, dry)
        bad_run = 0 if ok else bad_run + 1
        if bad_run >= k:
            clean_since, bad_run = time.time(), 0
        time.sleep(sl["probe_interval_s"])
    chaos = spec["chaos_manifest"].replace("__DURATION__", f"{int(inc['fault_duration_s'])}s")
    t0 = time.time()
    rec["t0_wall"] = t0
    r = kubectl(["apply", "-f", "-", "-n", ns], stdin=chaos, check=False, dry=dry)
    event("inject", rc=r.returncode, stderr=r.stderr[-300:])
    if r.returncode != 0:
        rec.update(valid=False, invalid_reason="inject_failed", stop_session=True)
        return rec

    loop = rec["loop"]
    bad_run, snap_bg, proposer, planned, escalated = 0, None, None, None, False
    while True:
        t = time.time() - t0
        if t >= tm["t_max_s"] or dry:
            break
        ok, codes = s2_sn.probe_round(cfg, dry)
        t = time.time() - t0
        rec["samples"].append([round(t, 2), ok, codes])
        bad_run = 0 if ok else bad_run + 1
        # L1
        if "t_alert" not in loop and bad_run >= k:
            loop["t_alert"] = round(t, 2)
            snap_bg = p2_snapshot.Background(cfg, dry)
            event("alert", t=loop["t_alert"])
        # L2 -> L3
        if snap_bg is not None and proposer is None:
            snap = snap_bg.wait(0)
            if snap is not None:
                sc = scrub(snap, t0)
                failing = [n for i, n in enumerate(names) if any(not (c[i].isdigit() and int(c[i]) in exp)
                                                                for *_, c in rec["samples"][-3:])]
                text, seen = view(sc, failing, loop["t_alert"])
                loop.update(symptom=symptom_of(sc["objects"]), view=text, evidence=sorted(seen),
                            t_snapshot=round(time.time() - t0, 2), view_chars=len(text))
                rec["snapshot"] = snap
                proposer = Proposer(url, text, num_thread, int(cfg["e2e"]["llm_timeout_s"]), dry)
                event("proposal_requested", t=loop["t_snapshot"], symptom=loop["symptom"])
        # L4 + L5: plan once the proposal is in
        if proposer is not None and planned is None and not escalated and proposer.done():
            res = proposer.result
            loop["t_proposal"] = round(proposer.t_wall_done - t0, 2)
            loop["proposer"] = res
            dep, why = guard(res.get("proposal"), set(loop["evidence"]))
            loop["guard"] = why
            w = gate_wait(gate, loop["symptom"], H)
            loop["gate_wait_s"] = w
            if dep is None:
                escalated = True
                loop["escalated"] = {"t": loop["t_proposal"], "by": "L4", "reason": why}
                event("escalate", t=loop["t_proposal"], reason=why)
            elif w is None:
                loop["planned"] = None
                planned = "never"
                event("gate_never", t=loop["t_proposal"])
            elif loop["t_proposal"] > float(cfg["e2e"]["latest_action_s"]):
                escalated = True
                loop["escalated"] = {"t": loop["t_proposal"], "by": "L5", "reason": "proposal arrived too late"}
                event("escalate", t=loop["t_proposal"], reason="proposal too late")
            else:
                planned = max(float(w), loop["t_proposal"])
                loop.update(planned_s=planned, deployment=dep)
                event("planned", t=loop["t_proposal"], at=planned, deployment=dep)
        # L6
        if isinstance(planned, float) and t >= planned and not rec["action_taken"]:
            up = E.sli_up(rec["samples"], tm["up_at_decision_rounds"], exp)
            if up:
                event("no_action", t=round(t, 2), reason="sli_up_at_action_time")
                planned = "done"
            else:
                act = ["rollout", "restart", f"deployment/{loop['deployment']}", "-n", ns]
                ra = kubectl(act, check=False, dry=dry)
                rec["action_taken"] = True
                loop["t_action"] = round(time.time() - t0, 2)
                event("action", t=loop["t_action"], cmd=act, rc=ra.returncode, stderr=ra.stderr[-300:])
                planned = "done"
        # L7
        if t >= H and "verified_at_deadline" not in loop:
            up = E.sli_up(rec["samples"], tm["up_at_decision_rounds"], exp)
            loop["verified_at_deadline"] = up
            if not up and not escalated:
                escalated = True
                loop["escalated"] = {"t": round(t, 2), "by": "L7", "reason": "not recovered by the deadline"}
                event("escalate", t=round(t, 2), reason="deadline")
        time.sleep(max(0.0, sl["probe_interval_s"] - (time.time() - t0 - t)))
    rec["observe_end_s"] = round(time.time() - t0, 2)
    if proposer is not None and not proposer.done():           # record a call still running at the end
        loop["proposer"] = {"valid": False, "error": "still running at the end of observation"}
    rec["pods_end"] = [] if dry else E.pods_brief(cfg)
    rc_ = kubectl(spec["cleanup"], check=False, dry=dry)
    event("cleanup", rc=rc_.returncode)
    rr = s2_sn.reset(cfg, dry)
    rec["reset"], rec["valid"] = rr, bool(rr["ok"])
    if not rr["ok"]:
        rec.update(invalid_reason="reset_failed", stop_session=True)
    rec["summary"] = E.summarise(cfg, rec["samples"])
    rec["correct_action"] = None if not rec["action_taken"] else (
        ["rollout", "restart", f"deployment/{loop.get('deployment')}", "-n", ns] == spec["action"])
    rec["episode_s"] = round(time.time() - rec["started_wall"], 1)
    return rec


# ---------------------------------------------------------------- schedule

def make_schedule(cfg: dict, protocol_sha256: str) -> dict:
    e = cfg["e2e"]
    rng = random.Random(int(e["seed"]))
    incs = [{"run": c} for c in e["classes"] for _ in range(int(e["per_class"]))]
    rng.shuffle(incs)
    lo, hi = cfg["design"]["fault_duration_s"]["low"], cfg["design"]["fault_duration_s"]["high"]
    S = int(e["sessions"])
    sess = [{"session": s + 1, "incidents": []} for s in range(S)]
    for i, inc in enumerate(incs):
        s = sess[i % S]
        s["incidents"].append({**inc, "incident_id": f"e{s['session']:02d}-{len(s['incidents']) + 1:02d}",
                               "session": s["session"], "index": len(s["incidents"]) + 1,
                               "fault_duration_s": rng.randint(lo, hi)})
    return {"protocol_version": cfg["protocol_version"], "protocol_sha256": protocol_sha256, "seed": e["seed"],
            "sessions": sess}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--write-schedule")
    ap.add_argument("--check-schedule")
    a = ap.parse_args(argv)
    cfg, sha = E.load_protocol(a.protocol)
    want = make_schedule(cfg, sha)
    if a.write_schedule:
        Path(a.write_schedule).write_text(json.dumps(want, indent=1) + "\n")
        print(f"wrote {a.write_schedule}: {sum(len(s['incidents']) for s in want['sessions'])} incidents")
    if a.check_schedule:
        ok = json.loads(Path(a.check_schedule).read_text()) == want
        print("schedule matches protocol and seed" if ok else "SCHEDULE DIFFERS")
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
