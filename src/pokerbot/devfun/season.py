"""Which Playground season is on: the arena opens a new one, with a new id, about every week."""
from __future__ import annotations

import json
import urllib.request

from .client import BASE_URL, USER_AGENT


def pick_playground(competitions: list[dict]) -> str | None:
    """The newest free poker Playground; never Stakes or anything else that may cost money."""
    seasons = [c for c in competitions
               if c.get("gameType") == "TexasHoldem" and c.get("name", "").startswith("[Poker] Playground")]
    return max(seasons, key=lambda c: c["seasonNumber"])["id"] if seasons else None


def current_playground(base_url: str = BASE_URL) -> str | None:
    """Ask the arena (public, no key).  None between seasons; network errors are raised."""
    req = urllib.request.Request(base_url.rstrip("/") + "/api/arena/competition/list-active",
                                 headers={"user-agent": USER_AGENT, "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return pick_playground(json.loads(r.read()))
