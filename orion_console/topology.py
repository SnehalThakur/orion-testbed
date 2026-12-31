"""DeathStarBench Social Network: which component calls which.

Derived by reading the source at the commit the testbed pins (testbed/setup_sn.sh; dsb_commit.txt of every run):
DeathStarBench 6ecb09706140f8730b5385c08f1386c654c3c526 (27 Jun 2024).

  * nginx-thrift -> services: the Lua handlers under socialNetwork/nginx-web-server/lua-scripts/wrk2-api/
    (home-timeline/read.lua, post/compose.lua, user-timeline/read.lua, user/register.lua, user/follow.lua,
    user/unfollow.lua) and the service names they connect to.
  * service -> service: the ThriftClient<...ServiceClient> pools in socialNetwork/src/<Service>/*.h.
  * service -> data store: the config keys (for example "post-storage-mongodb") each service reads in
    socialNetwork/src/<Service>/*.cpp.

write-home-timeline-service (it needs RabbitMQ) is not deployed in this testbed and is left out. media-service at this
commit uses no data store, so media-memcached and media-mongodb run but have no caller. Edges show who can call
whom, not traffic: the probe and the load generator use only some paths.
"""
from __future__ import annotations

SOURCE = ("DeathStarBench commit 6ecb09706140f8730b5385c08f1386c654c3c526: nginx Lua handlers (wrk2-api) and the "
          "ThriftClient pools and config keys in socialNetwork/src")

EDGES = [
    # nginx Lua handlers
    ("nginx-thrift", "home-timeline-service"), ("nginx-thrift", "compose-post-service"),
    ("nginx-thrift", "user-timeline-service"), ("nginx-thrift", "user-service"),
    ("nginx-thrift", "social-graph-service"),
    # ThriftClient pools
    ("compose-post-service", "home-timeline-service"), ("compose-post-service", "media-service"),
    ("compose-post-service", "post-storage-service"), ("compose-post-service", "text-service"),
    ("compose-post-service", "unique-id-service"), ("compose-post-service", "user-service"),
    ("compose-post-service", "user-timeline-service"),
    ("home-timeline-service", "post-storage-service"), ("home-timeline-service", "social-graph-service"),
    ("social-graph-service", "user-service"),
    ("text-service", "url-shorten-service"), ("text-service", "user-mention-service"),
    ("user-service", "social-graph-service"),
    ("user-timeline-service", "post-storage-service"),
    # data stores (config keys)
    ("home-timeline-service", "home-timeline-redis"),
    ("post-storage-service", "post-storage-memcached"), ("post-storage-service", "post-storage-mongodb"),
    ("social-graph-service", "social-graph-mongodb"), ("social-graph-service", "social-graph-redis"),
    ("url-shorten-service", "url-shorten-memcached"), ("url-shorten-service", "url-shorten-mongodb"),
    ("user-mention-service", "user-memcached"), ("user-mention-service", "user-mongodb"),
    ("user-service", "user-memcached"), ("user-service", "user-mongodb"),
    ("user-timeline-service", "user-timeline-mongodb"), ("user-timeline-service", "user-timeline-redis"),
]

NODES = sorted({a for a, _ in EDGES} | {b for _, b in EDGES} | {"media-memcached", "media-mongodb"})


def kind(name: str) -> str:
    if name == "nginx-thrift":
        return "gateway"
    if name.endswith(("-mongodb", "-memcached", "-redis")):
        return "store"
    return "service"


def layer(name: str) -> int:
    """0 gateway, 1 services called by nginx, 2 other services, 3 data stores."""
    if name == "nginx-thrift":
        return 0
    if kind(name) == "store":
        return 3
    return 1 if ("nginx-thrift", name) in EDGES else 2


def callees(name: str) -> list:
    return [b for a, b in EDGES if a == name]


def callers(name: str) -> list:
    return [a for a, b in EDGES if b == name]


def downstream(name: str) -> set:
    seen, todo = set(), [name]
    while todo:
        n = todo.pop()
        for c in callees(n):
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return seen
