"""Study 2 setup: seed posts after the upstream social-graph init (DRAFT, 27 Dec 2026).

The upstream script's --compose option writes up to 20 posts per user (about 9,600), too slow on one 4-vCPU
node under the Study 2 resource limits. This writes POSTS_PER_USER posts per registered user instead, with the
same form fields as the upstream script (scripts/init_social_graph.py, upload_compose), deterministic text, and
no mentions, URLs or media. Standard library only.

    python testbed/sn_seed_posts.py http://127.0.0.1:8080 962
"""
from __future__ import annotations

import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

POSTS_PER_USER = 2
WORKERS = 8


def compose(base: str, user: int, k: int) -> int:
    data = urllib.parse.urlencode({"username": f"username_{user}", "user_id": str(user),
                                   "text": f"seed post {k} of user {user}", "media_ids": "[]",
                                   "media_types": "[]", "post_type": "0"}).encode()
    req = urllib.request.Request(base + "/wrk2-api/post/compose", data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except Exception:                    # counted as a failure, never retried silently
        return 0


def main() -> int:
    base, n = sys.argv[1], int(sys.argv[2])
    jobs = [(u, k) for u in range(n) for k in range(POSTS_PER_USER)]
    with ThreadPoolExecutor(WORKERS) as ex:
        codes = list(ex.map(lambda j: compose(base, *j), jobs))
    ok = sum(1 for c in codes if c == 200)
    print(f"seed posts: {ok} of {len(jobs)} answered 200")
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
