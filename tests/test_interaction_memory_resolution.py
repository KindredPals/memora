import logging
import unittest
from datetime import datetime, timezone

from memora.graph_db.neo4j.interface import Neo4jGraphInterface


class _FakeNeo4jDateTime:
    def __init__(self, value):
        self._value = value

    def to_native(self):
        return self._value


class _FakeResult:
    def __init__(self, *, single_record=None, value_records=None):
        self._single_record = single_record
        self._value_records = value_records

    async def single(self):
        return self._single_record

    async def value(self, key, default=None):
        return self._value_records if self._value_records is not None else default


class _FakeTx:
    def __init__(self, result):
        self.query = None
        self.parameters = None
        self._result = result

    async def run(self, query, **parameters):
        self.query = query
        self.parameters = parameters
        return self._result


class _FakeSession:
    def __init__(self, tx):
        self._tx = tx

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute_read(self, func):
        return await func(self._tx)


class _FakeDriver:
    def __init__(self, tx):
        self._tx = tx

    def session(self, **kwargs):
        return _FakeSession(self._tx)


def _build_graph(tx):
    graph = object.__new__(Neo4jGraphInterface)
    graph.driver = _FakeDriver(tx)
    graph.database = "test-db"
    graph.associated_vector_db = None
    graph.logger = logging.getLogger("test.memora.interaction")
    return graph


def _memory_payload():
    timestamp = _FakeNeo4jDateTime(datetime(2026, 4, 3, tzinfo=timezone.utc))
    return {
        "org_id": "org-1",
        "user_id": "user-1",
        "agent_id": "agent-1",
        "interaction_id": "interaction-1",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
        "memories": [
            {
                "org_id": "org-1",
                "user_id": "user-1",
                "agent_id": "agent-1",
                "interaction_id": "interaction-1",
                "memory_id": "memory-1",
                "memory": "Alice likes tea with Helper Bot.",
                "obtained_at": timestamp,
                "message_sources": [],
            }
        ],
    }


class InteractionMemoryResolutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_interaction_uses_builtin_replace_for_memory_resolution(self):
        tx = _FakeTx(_FakeResult(single_record={"interaction": _memory_payload()}))
        graph = _build_graph(tx)

        interaction = await graph.get_interaction(
            "org-1",
            "user-1",
            "interaction-1",
            with_messages=False,
            with_memories=True,
        )

        self.assertNotIn("apoc.text.replace", tx.query)
        self.assertIn("replace(mem.memory", tx.query)
        self.assertEqual(interaction.memories[0].memory, "Alice likes tea with Helper Bot.")

    async def test_get_all_user_interactions_uses_builtin_replace_for_memory_resolution(self):
        tx = _FakeTx(_FakeResult(value_records=[_memory_payload()]))
        graph = _build_graph(tx)

        interactions = await graph.get_all_user_interactions(
            "org-1",
            "user-1",
            with_their_messages=False,
            with_their_memories=True,
            skip=0,
            limit=1,
        )

        self.assertNotIn("apoc.text.replace", tx.query)
        self.assertIn("replace(mem.memory", tx.query)
        self.assertEqual(interactions[0].memories[0].memory, "Alice likes tea with Helper Bot.")


if __name__ == "__main__":
    unittest.main()
