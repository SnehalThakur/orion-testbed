"""Phase 2 SLI probe: the P1 targets plus an optional body check on the frontend page.

DRAFT for T3 (22 Nov 2026). Not yet run on the cluster. runner.py is not changed, so
Paper 1 and E4 protocols behave exactly as before.

Why a body check: at Bank of Anthos db35fea the frontend's /home page catches backend
errors and still answers 200; a missing balance is drawn as "$---" (frontend/api_call.py
L40-52, frontend.py L652-655). A status-code check cannot see a bad frontend setting.

A target may be
    "http://..."                                   status code only (as in P1)
    {url: ..., auth: true}                         bearer token (as in P1)
    {url: ..., cookie: true,                       token sent as the frontend cookie
     body_must_not_contain: "$---"}                round fails if the body holds this text
One target gives one output line: the HTTP code, plus " body" when the marker was found.
"200 body" is not a number, so runner.parse_codes/probe_round logic counts it as failed.
"""
from __future__ import annotations

from .runner import kubectl, parse_codes

BODY_FILE = "/tmp/orion_body"


def _target(tg) -> dict:
    return {"url": tg} if isinstance(tg, str) else dict(tg)


def target_cmd(tg, t: int, tok: str, cookie_name: str = "token") -> str:
    d = _target(tg)
    url = d["url"]
    hdr = ""
    if d.get("auth"):
        hdr += f'-H "Authorization: Bearer $(cat {tok} 2>/dev/null)" '
    if d.get("cookie"):
        hdr += f'-b "{cookie_name}=$(cat {tok} 2>/dev/null)" '
    mark = d.get("body_must_not_contain")
    if mark is None:
        return f"curl -s -o /dev/null -m {t} {hdr}-w '%{{http_code}}' {url}; echo"
    if "'" in mark or "\n" in mark:
        raise ValueError("body marker must not contain a quote or a newline")
    # rm first, so a failed request never reuses an old body
    return (f"rm -f {BODY_FILE}; curl -s -o {BODY_FILE} -m {t} {hdr}-w '%{{http_code}}' {url}; "
            f"grep -qF -e '{mark}' {BODY_FILE} 2>/dev/null && printf ' body'; echo")


def probe_script(cfg: dict) -> str:
    t = int(cfg["sli"]["request_timeout_s"])
    tok = cfg["sli"].get("token", {}).get("file", "/tmp/orion_token")
    cookie = cfg["sli"].get("cookie_name", "token")
    return "; ".join(target_cmd(tg, t, tok, cookie) for tg in cfg["sli"]["targets"])


def round_ok(codes: list, expected: list, subset: int | None = None) -> bool:
    """All targets (or the first `subset`, e.g. the 8 P1 targets) answered an expected code."""
    use = codes if subset is None else codes[:subset]
    return all(c.isdigit() and int(c) in expected for c in use)


def probe_round(cfg: dict, dry: bool) -> tuple[bool, list]:
    n = len(cfg["sli"]["targets"])
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", probe_script(cfg)],
                check=False, dry=dry, timeout=cfg["sli"].get("round_timeout_s"))
    if not dry and r.returncode == 124 and r.stderr == "timeout":
        return False, ["exec-timeout"] * n
    codes = ["200"] * n if dry else parse_codes(r.stdout, n)
    return round_ok(codes, cfg["sli"]["expected_codes"]), codes
