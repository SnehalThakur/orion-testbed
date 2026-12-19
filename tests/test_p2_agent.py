"""Tests for the LLM agent baseline harness (orion_pilot/p2_agent.py): the operator's view, parsing, and a
full run against a fake Ollama server (no model, no GPU)."""
import http.server
import json
import re
import threading
from pathlib import Path

import pytest

from orion_pilot import p2_agent as G

ROOT = Path(__file__).resolve().parents[1]
stored = pytest.mark.skipif(not (ROOT / "runs_t4b" / "SHA256SUMS.txt").exists(), reason="no stored pilot runs")
TARGET = {"PFL": "ledgerwriter:8080/ready", "PFB": "balancereader:8080/ready", "PFT": "transactionhistory:8080/ready"}


@stored
def test_view_has_the_symptom_and_no_injection_trace():
    n = 0
    for r in G.episodes(ROOT / "runs_t4b"):
        v = G.SYSTEM + G.user_prompt(G.render(r))
        assert not re.search(r"chaos|/pause[:@]|definition changed|inject|experiment", v, re.I), r["episode_id"]
        assert not re.search(r"\bfault\b", v, re.I), r["episode_id"]
        assert len(v) <= 12_000
        run = r["run"]
        if run in TARGET:
            assert TARGET[run] in v.splitlines()[1], (r["episode_id"], v.splitlines()[1])
        assert "kubectl " + " ".join(r["spec"]["action"]) in v
        assert str(r.get("fault_duration_s")) not in v.splitlines()[0]
        n += 1
    assert n == 56


@pytest.mark.parametrize("text,want,valid", [
    ('{"135": "act_60", "240": "act_180", "480": "never", "reason": "x"}', {"135": 60, "240": 180, "480": None}, True),
    ('<think>long</think>\nSure: {"135":"ACT_120","240":"act_120","480":"act_420","reason":""}', {"135": 120, "240": 120, "480": 420}, True),
    ('{"135": "act_90", "240": "never", "480": "never"}', {"135": 60, "240": 60, "480": 60}, False),
    ('{"135": "act_180", "240": "act_240", "480": "act_300"}', {"135": 60, "240": 60, "480": 60}, False),
    ('{"135": "act_120", "240": "act_180", "480": "act_420", "reason": ""}', {"135": 120, "240": 180, "480": 420}, True),
    ('{"135": "act_60"}', {"135": 60, "240": 60, "480": 60}, False),
    ("I would restart now.", {"135": 60, "240": 60, "480": 60}, False),
])
def test_parse(text, want, valid):
    assert G.parse(text) == (want, valid)


class Fake(http.server.BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.calls.append(body)
        ans = {"135": "act_60", "240": "act_120", "480": "never", "reason": "test"}
        out = json.dumps({"message": {"content": json.dumps(ans)}, "prompt_eval_count": 2500, "eval_count": 30}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        if self.path == "/api/version":
            out = {"version": "0.0.test"}
        elif self.path == "/api/tags":
            out = {"models": [{"name": "fake:1b", "model": "fake:1b", "digest": "abc123"}]}
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *a):
        pass


@stored
def test_run_resume_and_export_against_a_fake_server(tmp_path):
    srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    out = tmp_path / "a.jsonl"
    args = ["run", str(ROOT / "runs_t4b"), "--model", "fake:1b", "--out", str(out), "--url", url, "--pause", "0", "--limit", "3"]
    assert G.main(args) == 0 and G.main(args) == 0                       # second run resumes: 3 more, no repeats
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(recs) == 6 and len({r["episode_id"] for r in recs}) == 6
    assert all(r["valid"] and not r["truncated"] and not r["overflow"] and r["cpu"]
               and r["choice"] == {"135": 60, "240": 120, "480": None} for r in recs)
    body = Fake.calls[0]
    assert body["options"] == {"temperature": 0, "seed": G.SEED, "num_ctx": 6144} and body["format"] == G.SCHEMA
    assert "think" not in body and body["keep_alive"] == 0           # every call from scratch: no prompt cache
    assert all(r["fresh"] and r["num_thread"] is None for r in recs)
    assert all(r["ollama_version"] == "0.0.test" and r["model_digest"] == "abc123" for r in recs)   # weights recorded
    Fake.calls.clear()
    G.main(args[:-2] + ["--limit", "1", "--num-thread", "4", "--reuse", "--out", str(tmp_path / "b.jsonl")])
    assert Fake.calls[0]["options"]["num_thread"] == 4 and "keep_alive" not in Fake.calls[0]
    ex = G.export([out])
    assert set(ex) == {"fake:1b", "fake:1b@exec"} and len(ex["fake:1b"]) == 6 and len(ex["fake:1b@exec"]) == 6
    srv.shutdown()


def test_each_deadline_offers_only_earlier_times():
    assert G.ALLOWED[135] == ["act_60", "act_120", "never"]
    assert G.ALLOWED[240] == ["act_60", "act_120", "act_180", "never"]
    assert G.ALLOWED[480] == G.CHOICES
    assert G.SCHEMA["properties"]["135"]["enum"] == G.ALLOWED[135]


def test_temperature_guard_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(G, "gpu_temp", lambda: None)
    assert G.wait_cool(80, 70, log=lambda *_: None) is None
    seq = iter([85, 78, 69])
    monkeypatch.setattr(G, "gpu_temp", lambda: next(seq))
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    assert G.wait_cool(80, 70, log=lambda *_: None) == 69


@stored
def test_one_archive_only(tmp_path):
    first = sorted(l.split()[-1] for l in (ROOT / "runs_t4b" / "SHA256SUMS.txt").read_text().splitlines() if l.strip())[0]
    ids = [r["episode_id"] for r in G.episodes(ROOT / "runs_t4b", first)]
    assert ids and all(i.startswith("s01-") for i in ids)
    with pytest.raises(SystemExit):
        list(G.episodes(ROOT / "runs_t4b", "no-such.zip"))


def test_cpu_workflow_pins_the_laptop_setup():
    import yaml
    text = (ROOT / ".github" / "workflows" / "agents_cpu.yml").read_text()
    w = yaml.safe_load(text)
    assert w["env"]["OLLAMA_VERSION"] == "0.40.22"                 # the version on the laptop, 15 Dec 2026
    assert "python3 -m orion_pilot.p2_agent run" in text and '--zip "$ARCHIVE"' in text
    assert w["jobs"]["agents"]["timeout-minutes"] <= 360
    assert list(w[True]["workflow_dispatch"]["inputs"]) == ["folder", "archives", "model", "think", "limit", "repeat_check", "num_thread",
                                                                  "num_ctx", "parts"]


class Long(Fake):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        ans = {"135": "act_60", "240": "act_120", "480": "never", "reason": "x"}
        out = json.dumps({"message": {"content": json.dumps(ans), "thinking": "long reasoning"},
                          "prompt_eval_count": 3100, "eval_count": 5500}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)


@stored
def test_answer_past_the_context_window_is_invalid(tmp_path):
    """Seen on a runner (16 Dec): qwen3:8b wrote 5,508 tokens after a 3,103-token prompt with a 6,144 window."""
    srv = http.server.HTTPServer(("127.0.0.1", 0), Long)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp_path / "c.jsonl"
    G.main(["run", str(ROOT / "runs_t4b"), "--model", "fake:1b", "--out", str(out), "--pause", "0", "--limit", "1",
            "--url", f"http://127.0.0.1:{srv.server_port}"])
    (rec,) = [json.loads(l) for l in out.read_text().splitlines()]
    assert rec["overflow"] and not rec["valid"] and rec["choice"] == {"135": 60, "240": 60, "480": 60}
    assert rec["thinking"] == "long reasoning"
    srv.shutdown()


@stored
def test_parts_split_an_archive_without_overlap(tmp_path):
    srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    first = sorted(l.split()[-1] for l in (ROOT / "runs_t4b" / "SHA256SUMS.txt").read_text().splitlines() if l.strip())[0]
    all_ids = [r["episode_id"] for r in G.episodes(ROOT / "runs_t4b", first)]
    got = []
    for k in (1, 2, 3):
        out = tmp_path / f"p{k}.jsonl"
        G.main(["run", str(ROOT / "runs_t4b"), "--zip", first, "--part", f"{k}/3", "--model", "fake:1b", "--out", str(out),
                "--pause", "0", "--url", f"http://127.0.0.1:{srv.server_port}"])
        got.append([json.loads(l)["episode_id"] for l in out.read_text().splitlines()])
    assert sorted(sum(got, [])) == sorted(all_ids) and all(got)
    assert not set(got[0]) & set(got[1]) and not set(got[1]) & set(got[2])
    with pytest.raises(SystemExit):
        G.main(["run", str(ROOT / "runs_t4b"), "--part", "4/3", "--model", "x", "--out", str(tmp_path / "x.jsonl")])
    srv.shutdown()


def test_server_info_never_raises():
    assert G.server_info("http://127.0.0.1:9", "x", timeout=1) == {"ollama_version": None, "model_digest": None}


def test_executable_moves_late_answers():
    c = {"135": 60, "240": 120, "480": None}
    assert G.executable(c, None) == c
    assert G.executable(c, 0.5) == {"135": 120, "240": 120, "480": None}      # ready at 60.5 s: 60 is gone
    assert G.executable(c, 100) == {"135": None, "240": 180, "480": None}     # ready at 160 s: 180 < 240 only
    assert G.executable({"135": 60, "240": 60, "480": 420}, 400) == {"135": None, "240": None, "480": None}


def test_agents_answer_every_episode_the_analysis_keeps():
    snap = {"items": [1]}
    base = {"role": "study", "snapshot": snap}
    assert G.agent_eligible({**base, "valid": True})
    assert G.agent_eligible({**base, "valid": False, "invalid_reason": "reset_failed", "observe_end_s": 600.2})
    assert not G.agent_eligible({**base, "valid": False, "invalid_reason": "reset_failed", "observe_end_s": 300.0})
    assert not G.agent_eligible({**base, "valid": False, "invalid_reason": "inject_failed", "observe_end_s": 600.2})
    assert not G.agent_eligible({"role": "sentinel", "valid": True, "snapshot": snap})
    assert not G.agent_eligible({"role": "study", "valid": True, "snapshot": {}})
