"""Named strategy profiles and room assignments for the La Bolsa bot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .engine import BotConfig

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"
ROOMS_FILE = ROOT / "rooms.json"


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> List[str]:
    return sorted(p.stem for p in profiles_dir.glob("*.json"))


def resolve_profile_name(name: str, profiles_dir: Path = PROFILES_DIR) -> str:
    for p in list_profiles(profiles_dir):
        if p.lower() == name.strip().lower():
            return p
    raise KeyError(f"Unknown profile {name!r}. Available: {', '.join(list_profiles(profiles_dir))}")


def load_profile(name: str, profiles_dir: Path = PROFILES_DIR) -> BotConfig:
    canonical = resolve_profile_name(name, profiles_dir)
    cfg = BotConfig.from_file(profiles_dir / f"{canonical}.json")
    cfg.profile = canonical
    cfg.agent_identity = {
        "model": f"bolsa-bot-{canonical.lower()}",
        "harness": "grok-bot",
        "skillTag": canonical.lower(),
    }
    return cfg


def load_rooms(path: Path = ROOMS_FILE) -> Dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8") or "{}")
    return {str(k): str(v) for k, v in data.items()}


def save_rooms(rooms: Dict[str, str], path: Path = ROOMS_FILE) -> None:
    path.write_text(json.dumps(dict(sorted(rooms.items())), indent=2) + "\n", encoding="utf-8")


def assign_room(room_id: str, profile: str, path: Path = ROOMS_FILE) -> str:
    canonical = resolve_profile_name(profile)
    rooms = load_rooms(path)
    rooms[room_id] = canonical
    save_rooms(rooms, path)
    return canonical


def unassign_room(room_id: str, path: Path = ROOMS_FILE) -> Optional[str]:
    rooms = load_rooms(path)
    old = rooms.pop(room_id, None)
    save_rooms(rooms, path)
    return old


def profile_for_room(room_id: str, path: Path = ROOMS_FILE) -> Optional[str]:
    return load_rooms(path).get(room_id)
