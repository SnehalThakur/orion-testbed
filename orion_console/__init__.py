"""ORION operations console: a read-only observability and incident console for ORION's loop on DeathStarBench
Social Network. New package, 31 Dec 2026. It changes no ORION file and takes no action on the cluster.

Modules: store (SQLite), collector (live, read-only kubectl), live_hooks (streams ORION's loop from inside its
process), analytics (log parsing and the console's own, unevaluated, supporting signals), topology (call graph from
the DeathStarBench source), recording (a finished run), server (FastAPI API and web UI), web/ (the UI).
"""
__version__ = "0.1.0"
