import json, tempfile, unittest
from pathlib import Path
from unittest import mock
from bolsa_bot import poller as P

class AutoUnassignTest(unittest.TestCase):
    def test_finished_room_is_unassigned(self):
        d = Path(tempfile.mkdtemp())
        rooms = d / "rooms.json"
        rooms.write_text(json.dumps({"done-room": "Aggro", "live-room": "Saboteur"}))
        states = {"done-room": {"snapshot": {"status": "finished", "game": {"result": {"winners": []}}}},
                  "live-room": {"snapshot": {"status": "lobby", "game": {}}}}
        p = P.Poller.__new__(P.Poller)
        p.rooms_path = rooms
        p.last_states = {}
        p.client = mock.Mock()
        p.client.poll_action_items.return_value = {"items": []}
        p.client.get_room_state.side_effect = lambda rid: states[rid]
        with mock.patch.object(P, "log_action"):
            p.run_once()
        self.assertEqual(json.loads(rooms.read_text()), {"live-room": "Saboteur"})

if __name__ == "__main__":
    unittest.main()
