"""Study 2: the LLM agents of Study 1 (orion_pilot/p2_agent.py, unchanged) on Social Network records.
DRAFT, 27 Dec 2026. The only change is the application named in the system prompt (s2_sn.AGENT_SYSTEM);
the user prompt, the operator's view, the scrubbing, the models, settings, seed and fallback are Study 1's.

    python -m orion_pilot.s2_agent run runs_s2 --model qwen2.5:7b --out agents_s2/...
    python -m orion_pilot.s2_agent export ...      (as p2_agent)
"""
from __future__ import annotations

import sys

from . import p2_agent, s2_sn


def install() -> None:
    p2_agent.SYSTEM = s2_sn.AGENT_SYSTEM


if __name__ == "__main__":
    install()
    sys.exit(p2_agent.main())
