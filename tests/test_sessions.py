"""会话记忆测试。"""

from __future__ import annotations

import unittest

from kb_agent.sessions import SessionStore


class SessionStoreTest(unittest.TestCase):
    def test_append_and_history(self) -> None:
        store = SessionStore(max_turns=3)
        store.append("s1", "q1", "a1", mode="rag")
        store.append("s1", "q2", "a2", mode="agent")
        history = store.history("s1")
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0], {"role": "user", "content": "q1"})
        self.assertEqual(history[-1], {"role": "assistant", "content": "a2"})
        self.assertEqual(store.count(), 1)

    def test_max_turns_trims_oldest(self) -> None:
        store = SessionStore(max_turns=2)
        store.append("s1", "q1", "a1")
        store.append("s1", "q2", "a2")
        store.append("s1", "q3", "a3")
        history = store.history("s1")
        self.assertEqual([m["content"] for m in history], ["q2", "a2", "q3", "a3"])
        self.assertEqual(len(store.get_turns("s1")), 2)

    def test_clear_and_unknown_session(self) -> None:
        store = SessionStore()
        store.append("s1", "q", "a")
        self.assertTrue(store.clear("s1"))
        self.assertFalse(store.clear("s1"))
        self.assertEqual(store.history("missing"), [])
        self.assertEqual(store.get_turns("missing"), [])

    def test_ttl_expiry(self) -> None:
        store = SessionStore(ttl_seconds=10)
        store.append("s1", "q", "a")
        # 手动把更新时间调早，触发过期清理
        store._sessions["s1"]["updated_at"] -= 20
        self.assertEqual(store.history("s1"), [])
        self.assertEqual(store.count(), 0)


if __name__ == "__main__":
    unittest.main()
