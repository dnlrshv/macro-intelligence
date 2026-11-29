"""Resolution orchestration, persisted leaderboards and forecaster page queries."""

from importlib import import_module

__all__ = ["BuildResult", "ResolveResult", "build_leaderboard", "forecaster_page", "resolve"]


def __getattr__(name: str):
    # Registering CLI commands should not load pandas/numpy or connect to a database.
    modules = {
        "ResolveResult": "engine",
        "resolve": "engine",
        "BuildResult": "leaderboard",
        "build_leaderboard": "leaderboard",
        "forecaster_page": "pages",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f"mi.resolution.{modules[name]}"), name)
