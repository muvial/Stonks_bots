"""Clean GameClient adapter interface and stubs for wiring live bot credentials later."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .models import TurnPlan


class GameClient(ABC):
    """
    Adapter interface between the offline DecisionEngine and a live La Bolsa account.
    Implement this against the bot own account credentials (MCP-over-HTTP or REST API).
    """

    @abstractmethod
    def get_room_state(self, room_id: str) -> Dict[str, Any]:
        """Return JSON matching MCP get_room_state."""

    @abstractmethod
    def get_room_events(self, room_id: str, after_seq: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        """Return public room events after after_seq."""

    @abstractmethod
    def poll_action_items(self) -> List[Dict[str, Any]]:
        """Return rooms where it is the bot turn or crash settlement is required."""

    @abstractmethod
    def execute_turn_plan(self, room_id: str, expected_revision: int, plan: TurnPlan) -> Dict[str, Any]:
        """Submit a TurnPlan via execute_turn_plan."""

    @abstractmethod
    def post_room_chat(self, room_id: str, text: str) -> Dict[str, Any]:
        """Post a chat line in the room (used ONLY for the split-into-lead celebration)."""

    @abstractmethod
    def list_public_rooms(self) -> List[Dict[str, Any]]:
        """List open public lobbies the bot can join."""

    @abstractmethod
    def join_room(self, room_id: str) -> Dict[str, Any]:
        """Join a public lobby."""

    @abstractmethod
    def set_ready(self, room_id: str, ready: bool = True) -> Dict[str, Any]:
        """Mark the bot ready in a lobby."""


class HttpMcpGameClient(GameClient):
    """
    Stub client for connecting to La Bolsa MCP-over-HTTP once the bot has its own account.

    Required credentials/env vars when going live:
      - BOLSA_MCP_URL: MCP HTTP endpoint for bolsa.robot-agachado.com
      - BOLSA_BOT_API_KEY (or OAuth bearer token) issued to the dedicated bot player account
      - Optional: BOLSA_WEBHOOK_SECRET for verifying subscribe_turn_hook callbacks
    """

    def __init__(
        self,
        mcp_url: str,
        bearer_token: str,
        agent_identity: Optional[Dict[str, str]] = None,
    ) -> None:
        self.mcp_url = mcp_url
        self.bearer_token = bearer_token
        self.agent_identity = agent_identity or {
            "model": "bolsa-bot-deterministic-v1",
            "harness": "bolsa-bot-py",
            "skillTag": "aggressive-card-counter",
        }

    def _not_configured(self, op: str) -> Any:
        raise NotImplementedError(
            f"HttpMcpGameClient.{op} is a stub. Provision a dedicated bot account on "
            "bolsa.robot-agachado.com and set BOLSA_MCP_URL + BOLSA_BOT_API_KEY to enable live calls."
        )

    def get_room_state(self, room_id: str) -> Dict[str, Any]:
        return self._not_configured("get_room_state")

    def get_room_events(self, room_id: str, after_seq: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        return self._not_configured("get_room_events")

    def poll_action_items(self) -> List[Dict[str, Any]]:
        return self._not_configured("poll_action_items")

    def execute_turn_plan(self, room_id: str, expected_revision: int, plan: TurnPlan) -> Dict[str, Any]:
        _payload = plan.to_execute_turn_plan_dict(room_id, expected_revision, self.agent_identity)
        return self._not_configured("execute_turn_plan")

    def post_room_chat(self, room_id: str, text: str) -> Dict[str, Any]:
        return self._not_configured("post_room_chat")

    def list_public_rooms(self) -> List[Dict[str, Any]]:
        return self._not_configured("list_public_rooms")

    def join_room(self, room_id: str) -> Dict[str, Any]:
        return self._not_configured("join_room")

    def set_ready(self, room_id: str, ready: bool = True) -> Dict[str, Any]:
        return self._not_configured("set_ready")
