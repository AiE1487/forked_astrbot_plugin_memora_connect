"""
Phase 1 测试：schema + repository（真实 SQLite，临时目录）。
"""

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(
    [
        "storage.schema",
        "storage.repository",
        "domain.models",
        "domain.scoring",
        "application.visualization",
    ]
)
models = mods["memora.domain.models"]
repo_mod = mods["memora.storage.repository"]
vis_mod = mods["memora.application.visualization"]
Memory = models.Memory
Session = models.Session


def _memory(mid, scope="s1", content="内容", **kw):
    kw.setdefault("created_at", kw.pop("now", time.time()))
    kw.setdefault("last_accessed", kw["created_at"])
    return Memory(id=mid, scope_id=scope, content=content, **kw)


class TestMemoryCrud:
    def test_upsert_and_get(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="我昨天去吃了火锅"))
            m = repo.get_memory("m1")
            assert m is not None
            assert m.scope_id == "s1"
            assert m.participants == []
            assert m.strength == 1.0
        finally:
            repo.close()

    def test_upsert_updates_in_place(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="旧", created_at=1.0))
            m = _memory("m1", content="新", created_at=2.0)
            repo.upsert_memory(m)
            m2 = repo.get_memory("m1")
            assert m2.content == "新"
            # 更新不重置创建时间
            assert m2.created_at == 1.0
        finally:
            repo.close()

    def test_hard_delete(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1"))
            assert repo.delete_memory("m1") is True
            assert repo.get_memory("m1") is None
            assert repo.delete_memory("m1") is False
        finally:
            repo.close()

    def test_delete_memory_without_fts5(self, tmp_path, monkeypatch):
        monkeypatch.setattr(repo_mod.schema, "_try_create_fts", lambda conn: False)
        monkeypatch.setattr(repo_mod.schema, "has_fts", lambda conn: False)
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            assert repo.fts_enabled is False
            repo.upsert_memory(_memory("m1", content="没有FTS5也能删"))
            assert repo.get_memory("m1") is not None
            assert repo.delete_memory("m1") is True
            assert repo.get_memory("m1") is None
            assert repo.delete_memory("m1") is False
        finally:
            repo.close()

    def test_scope_isolation(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", scope="A", content="私密"))
            repo.upsert_memory(_memory("m2", scope="B", content="火锅"))
            assert repo.search_memories_by_like("B", "火锅")[0].id == "m2"
            assert repo.search_memories_by_like("A", "火锅") == []
            assert repo.ids_from_fts('"火锅"', "A") == []
        finally:
            repo.close()

    def test_fts_and_like(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="我们一起去了电影院"))
            assert repo.fts_enabled is True
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
            assert repo.search_memories_by_like("s1", "电影院")[0].id == "m1"
            # 2 字词 trigram 覆盖不到，LIKE 兜底必须生效
            assert repo.search_memories_by_like("s1", "电影")[0].id == "m1"
        finally:
            repo.close()

    def test_fts_survives_reopen(self, tmp_path):
        db_path = str(tmp_path / "t.db")
        repo = repo_mod.MemoryRepository(db_path)
        try:
            repo.upsert_memory(_memory("m1", content="我们一起去了电影院"))
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
        finally:
            repo.close()
        repo = repo_mod.MemoryRepository(db_path)
        try:
            assert repo.fts_enabled is True
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
        finally:
            repo.close()

    def test_fts_rebuilds_partial_legacy_index(self, tmp_path):
        db_path = str(tmp_path / "t.db")
        repo = repo_mod.MemoryRepository(db_path)
        try:
            repo.upsert_memory(_memory("m1", content="去电影院"))
            repo.upsert_memory(_memory("m2", content="吃火锅了"))
            # 模拟旧版重启后 FTS 非空但只含部分新记忆
            repo._execute("DELETE FROM memories_fts WHERE mem_id = ?", ("m1",))
            assert repo.ids_from_fts('"电影院"', "s1") == []
            assert repo.ids_from_fts('"火锅了"', "s1") == ["m2"]
        finally:
            repo.close()
        repo = repo_mod.MemoryRepository(db_path)
        try:
            assert repo.fts_enabled is True
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
            assert repo.ids_from_fts('"火锅了"', "s1") == ["m2"]
        finally:
            repo.close()

    def test_fts_rebuilds_after_all_rows_deleted(self, tmp_path):
        db_path = str(tmp_path / "t.db")
        repo = repo_mod.MemoryRepository(db_path)
        try:
            repo.upsert_memory(_memory("m1", content="去电影院"))
            repo.upsert_memory(_memory("m2", content="吃火锅了"))
            repo._execute("DELETE FROM memories_fts")
        finally:
            repo.close()
        repo = repo_mod.MemoryRepository(db_path)
        try:
            assert repo.fts_enabled is True
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
            assert repo.ids_from_fts('"火锅了"', "s1") == ["m2"]
        finally:
            repo.close()

    def test_like_escapes_wildcards(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="普通记忆"))
            repo.upsert_memory(_memory("m2", content="有_下划线"))
            repo.upsert_memory(_memory("m3", content="100%完成"))
            assert [
                m.id for m in repo.search_memories_by_like("s1", "_")
            ] == ["m2"]
            assert [
                m.id for m in repo.search_memories_by_like("s1", "%")
            ] == ["m3"]
            assert [
                m.id for m in repo.search_memories_by_like("s1", "普通")
            ] == ["m1"]
        finally:
            repo.close()

    def test_touch_and_update_fields(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="原"))
            repo.touch_memory("m1", now=999.0)
            m = repo.get_memory("m1")
            assert m.last_accessed == 999.0 and m.access_count == 1
            assert repo.update_memory_fields("m1", content="改", strength=0.5) is True
            m = repo.get_memory("m1")
            assert m.content == "改" and m.strength == 0.5
            assert repo.update_memory_fields("nope", content="x") is False
        finally:
            repo.close()


class TestElementsAndConnections:
    def test_get_or_create_idempotent(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            e1 = repo.get_or_create_element("s1", "张三", "person", 1.0)
            e2 = repo.get_or_create_element("s1", "张三", "person", 2.0)
            e3 = repo.get_or_create_element("s2", "张三", "person", 3.0)
            assert e1.id == e2.id
            assert e3.id != e1.id
            assert e2.category == "person"
        finally:
            repo.close()

    def test_get_or_create_updates_category(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            created = repo.get_or_create_element("s1", "张三", "person", 1.0)
            updated = repo.get_or_create_element("s1", "张三", "place", 5.0)
            assert updated.id == created.id
            assert updated.category == "place"
            assert updated.created_at == 1.0
            assert updated.last_accessed == 1.0
            assert repo.get_element(created.id).category == "place"
            fallback = repo.get_or_create_element("s1", "张三", "未知", 6.0)
            assert fallback.category == "trait"
            assert repo.get_element(created.id).category == "trait"
        finally:
            repo.close()

    def test_list_elements_empty_scope_returns_all_scopes(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            e1 = repo.get_or_create_element("g1", "张三", "person", 1.0)
            e2 = repo.get_or_create_element("g2", "火锅", "object", 2.0)
            repo.upsert_memory(_memory("m1", scope="g1", content="c1", created_at=1.0))
            repo.upsert_memory(_memory("m2", scope="g2", content="c2", created_at=2.0))
            repo.link_memory_element("m1", e1.id, "subject")
            repo.link_memory_element("m2", e1.id, "")

            all_elems = {e.id: e for e in repo.list_elements("")}
            assert set(all_elems) == {e1.id, e2.id}
            got = all_elems[e2.id]
            assert got.scope_id == "g2"
            assert got.name == "火锅"
            assert got.category == "object"
            assert got.created_at == 2.0
            assert got.last_accessed == 2.0
            assert got.access_count == 0
            assert [e.id for e in repo.list_elements("g1")] == [e1.id]
            assert [m.id for m in repo.get_element_memories(e1.id)] == ["m2", "m1"]
        finally:
            repo.close()

    def test_rename_delete_element(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            e = repo.get_or_create_element("s1", "旧名", "person", 1.0)
            assert repo.rename_element(e.id, "新名") is True
            assert repo.get_element(e.id).name == "新名"
            assert repo.delete_element(e.id) is True
            assert repo.get_element(e.id) is None
        finally:
            repo.close()

    def test_link_and_query_memories(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_memory(_memory("m1", content="和张三吃饭"))
            e = repo.get_or_create_element("s1", "张三", "person", 1.0)
            repo.link_memory_element("m1", e.id, "subject")
            links = repo.get_memory_elements("m1")
            assert links[0][0].id == e.id and links[0][1] == "subject"
            mems = repo.get_element_memories(e.id)
            assert [m.id for m in mems] == ["m1"]
        finally:
            repo.close()

    def test_get_element_memories_scope_filter(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            e = repo.get_or_create_element("s1", "张三", "person", 1.0)
            repo.upsert_memory(_memory("m1", scope="s1", content="同 scope",
                                       created_at=1.0))
            repo.upsert_memory(_memory("m2", scope="s2", content="跨 scope",
                                       created_at=2.0))
            repo.link_memory_element("m1", e.id, "subject")
            repo.link_memory_element("m2", e.id, "")
            assert [m.id for m in repo.get_element_memories(e.id)] == ["m2", "m1"]
            assert [
                m.id for m in repo.get_element_memories(e.id, scope_id="s1")
            ] == ["m1"]
            assert repo.get_element_memories(e.id, scope_id="s3") == []
        finally:
            repo.close()

    def test_connection_canonical_and_removal(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            a = repo.get_or_create_element("s1", "阿", "person", 1.0)
            b = repo.get_or_create_element("s1", "彪", "person", 1.0)
            repo.upsert_connection(a.id, b.id, "同学", 1.0)
            repo.upsert_connection(b.id, a.id, "同事", 2.0)  # 反向写入 = 覆盖同一条边
            conns = repo.list_connections("s1")
            assert len(conns) == 1
            # 规范序 (a,b) 存储，后写的关系描述胜出
            assert conns[0]["relation"] == "同事"
            assert repo.delete_connection(b.id, a.id) is True
            assert repo.list_connections("s1") == []
        finally:
            repo.close()

    def test_neighbors_excludes_self(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            a = repo.get_or_create_element("s1", "阿", "person", 1.0)
            b = repo.get_or_create_element("s1", "彪", "person", 1.0)
            c = repo.get_or_create_element("s1", "蔡", "person", 1.0)
            repo.upsert_connection(a.id, b.id, "朋友", 1.0)
            repo.upsert_connection(c.id, a.id, "亲戚", 1.0)
            assert repo.neighbor_elements({a.id}) == {b.id, c.id}
        finally:
            repo.close()

    def test_list_connections_empty_scope_keeps_orphan_edges(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            a = repo.get_or_create_element("g1", "阿", "person", 1.0)
            b = repo.get_or_create_element("g1", "彪", "person", 1.0)
            repo.upsert_connection(a.id, b.id, "朋友", 1.0)
            repo._execute(
                "INSERT INTO connections "
                "(from_element, to_element, relation, updated_at) "
                "VALUES (?, ?, ?, ?)",
                ("missing_from", "missing_to", "孤立", 2.0),
            )
            from_id, to_id = repo_mod.MemoryRepository.canonical_edge(a.id, b.id)

            all_conns = repo.list_connections("")
            assert {
                (
                    c["from_element"],
                    c["to_element"],
                    c["relation"],
                    c["updated_at"],
                )
                for c in all_conns
            } == {
                (from_id, to_id, "朋友", 1.0),
                ("missing_from", "missing_to", "孤立", 2.0),
            }
            scoped = repo.list_connections("g1")
            assert len(scoped) == 1
            assert scoped[0]["from_element"] == from_id
            assert scoped[0]["to_element"] == to_id
            assert scoped[0]["relation"] == "朋友"
            assert scoped[0]["updated_at"] == 1.0
        finally:
            repo.close()


class TestImpressions:
    def test_upsert_clamps_and_keeps_summary(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_impression("s1", "张三", 2.5, "很好", 1.0)
            imp = repo.get_impression("s1", "张三")
            assert imp.score == 1.0
            # 空 summary 不覆盖旧值
            repo.upsert_impression("s1", "张三", 0.3, "", 2.0)
            imp = repo.get_impression("s1", "张三")
            assert imp.score == 0.3 and imp.summary == "很好"
        finally:
            repo.close()

    def test_adjust_clamps(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_impression("s1", "张三", 0.5, "初识", 1.0)
            assert repo.adjust_impression("s1", "张三", -1.0, 2.0) == 0.0
            assert repo.adjust_impression("s1", "张三", 5.0, 3.0) == 1.0
        finally:
            repo.close()

    def test_adjust_impression_serializes_read_modify_write(
        self, tmp_path, monkeypatch
    ):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            repo.upsert_impression("s1", "张三", 0.5, "初识", now)
            original = repo.get_impression

            def slow_get(scope_id, subject):
                result = original(scope_id, subject)
                time.sleep(0.05)
                return result

            monkeypatch.setattr(repo, "get_impression", slow_get)
            results: list[float] = []
            barrier = threading.Barrier(2)

            def worker():
                barrier.wait(timeout=5)
                results.append(repo.adjust_impression("s1", "张三", 0.1, now))

            threads = [threading.Thread(target=worker) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
            assert all(not t.is_alive() for t in threads)
            assert sorted(results) == pytest.approx([0.6, 0.7])
            imp = repo.get_impression("s1", "张三")
            assert imp.score == pytest.approx(0.7)
            assert imp.summary == "初识"
        finally:
            repo.close()

    def test_list_and_stats(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.upsert_impression("s1", "张三", 0.8, "a", 1.0)
            repo.upsert_impression("s2", "李四", 0.4, "b", 1.0)
            assert {i.subject for i in repo.list_impressions("s1")} == {"张三"}
            assert len(repo.list_impressions()) == 2
        finally:
            repo.close()


class TestVisualizationScope:
    def test_element_stats_and_graph_filter_scope(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            e = repo.get_or_create_element("s1", "张三", "person", 1.0)
            repo.upsert_memory(_memory("m1", scope="s1", content="同 scope",
                                       created_at=1.0))
            repo.upsert_memory(_memory("m2", scope="s2", content="跨 scope",
                                       created_at=2.0))
            repo.link_memory_element("m1", e.id, "subject")
            # 模拟旧数据残留的跨 scope 链接
            repo.link_memory_element("m2", e.id, "")
            stats = vis_mod._element_stats(repo, [e], "s1")
            assert stats[e.id]["count"] == 1
            data = vis_mod.prepare_graph_data(repo, "s1")
            assert data["error"] is None
            node = next(n for n in data["nodes"] if n["id"] == e.id)
            assert node["count"] == 1
            assert node["avg_strength"] == pytest.approx(1.0)
        finally:
            repo.close()


class TestSessions:
    def test_upsert_preserves_created_at(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            s = Session(id="s_1", scope_id="s1", topic="旅行计划", status="ongoing",
                        rounds=2, keywords=["旅行"], created_at=1.0, updated_at=1.0)
            repo.upsert_session(s)
            s.topic = "假期旅行计划"
            s.rounds = 3
            s.created_at = 999.0
            repo.upsert_session(s)
            got = repo.get_session("s_1")
            assert got.topic == "假期旅行计划" and got.rounds == 3
            assert got.created_at == 1.0
            assert got.keywords == ["旅行"]
        finally:
            repo.close()

    def test_list_by_status(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            repo.upsert_session(Session(id="a", scope_id="s1", topic="t1",
                                        status="open_question", created_at=now, updated_at=now))
            repo.upsert_session(Session(id="b", scope_id="s1", topic="t2",
                                        status="completed", created_at=now, updated_at=now))
            assert {s.id for s in repo.list_sessions("s1")} == {"a", "b"}
            assert {s.id for s in repo.list_sessions("s1", status="completed")} == {"b"}
        finally:
            repo.close()

    def test_list_sessions_status_and_limit_order(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            repo.upsert_session(Session(id="a", scope_id="s1", status="completed",
                                        created_at=now, updated_at=now + 1))
            repo.upsert_session(Session(id="b", scope_id="s1", status="ongoing",
                                        created_at=now, updated_at=now + 3))
            repo.upsert_session(Session(id="c", scope_id="s1", status="completed",
                                        created_at=now, updated_at=now + 2))
            repo.upsert_session(Session(id="d", scope_id="s2", status="completed",
                                        created_at=now, updated_at=now + 4))
            assert [s.id for s in repo.list_sessions("s1")] == ["b", "c", "a"]
            assert [
                s.id for s in repo.list_sessions("s1", status="completed")
            ] == ["c", "a"]
            assert [
                s.id for s in repo.list_sessions("s1", status="completed", limit=1)
            ] == ["c"]
            assert [s.id for s in repo.list_sessions("s1", limit=2)] == ["b", "c"]
        finally:
            repo.close()

    def test_bad_keywords_json_falls_back_to_empty_list(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            repo.upsert_session(Session(id="s_1", scope_id="s1", topic="t",
                                        keywords=["正常"], created_at=now, updated_at=now))
            repo._execute(
                "UPDATE sessions SET keywords = ? WHERE id = ?", ("{bad", "s_1")
            )
            assert repo.get_session("s_1").keywords == []
            assert repo.list_sessions("s1")[0].keywords == []
            repo._execute(
                "UPDATE sessions SET keywords = ? WHERE id = ?", ("{}", "s_1")
            )
            assert repo.get_session("s_1").keywords == []
            assert repo.list_sessions("s1")[0].keywords == []
        finally:
            repo.close()


class TestRawBuffer:
    def test_append_list_trim_clear(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            for i in range(5):
                repo.append_raw("s1", f"消息{i}", f"u{i}", f"用户{i}", 1000.0 + i)
            rows = repo.list_raw("s1")
            assert [r["content"] for r in rows] == [f"消息{i}" for i in range(5)]
            repo.trim_raw("s1", 3)
            rows = repo.list_raw("s1")
            assert [r["content"] for r in rows] == ["消息2", "消息3", "消息4"]
            assert rows[0]["sender_name"] == "用户2"
            repo.clear_raw("s1")
            assert repo.list_raw("s1") == []
        finally:
            repo.close()

    def test_list_raw_returns_newest_and_delete_raw_seqs(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            for i in range(5):
                repo.append_raw("s1", f"消息{i}", f"u{i}", f"用户{i}", 1000.0 + i)
            repo.append_raw("s2", "其它范围", "u9", "用户9", 1000.0)
            newest = repo.list_raw("s1", 2)
            assert [r["content"] for r in newest] == ["消息3", "消息4"]
            seqs = [r["seq"] for r in newest]
            assert repo.delete_raw_seqs("s1", seqs) == 2
            assert repo.list_raw("s1", 10)[0]["content"] == "消息0"
            assert [r["content"] for r in repo.list_raw("s1")] == [
                "消息0", "消息1", "消息2"
            ]
            assert repo.count_raw("s1") == 3
            assert repo.count_raw_before("s1", seqs[0]) == 3
            assert repo.count_raw_before("s1", seqs[1]) == 3
            assert repo.delete_raw_seqs("s1", []) == 0
            assert [r["content"] for r in repo.list_raw("s2")] == ["其它范围"]
        finally:
            repo.close()

    def test_raw_scope_last_ts(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.append_raw("s1", "旧", "u1", "甲", 100.0)
            repo.append_raw("s1", "新", "u1", "甲", 200.0)
            repo.append_raw("s2", "另一条", "u2", "乙", 150.0)
            assert repo.raw_scope_last_ts() == {"s1": 200.0, "s2": 150.0}
        finally:
            repo.close()


class TestScopeDiagnostics:
    def test_all_scope_ids_covers_five_tables_and_list_scopes_unchanged(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            repo.upsert_memory(_memory("m1", scope="sc_mem"))
            repo.get_or_create_element("sc_elem", "张三", "person", now)
            repo.upsert_impression("sc_imp", "李四", 0.6, "可靠", now)
            repo.upsert_session(Session(id="s_sess", scope_id="sc_sess", topic="t",
                                        created_at=now, updated_at=now))
            repo.append_raw("sc_raw", "旧群消息", "u1", "甲", now)
            repo.upsert_memory(_memory("m_def", scope="default"))
            assert repo.all_scope_ids() == {
                "sc_mem", "sc_elem", "sc_imp", "sc_sess", "sc_raw", "default",
            }
            # list_scopes 保持原有语义：仅 memories/elements/impressions 并集
            assert set(repo.list_scopes()) == {"sc_mem", "sc_elem", "sc_imp", "default"}
            assert "sc_sess" not in repo.list_scopes()
            assert "sc_raw" not in repo.list_scopes()
        finally:
            repo.close()


class TestMetaAndStats:
    def test_meta_roundtrip(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            repo.set_meta("k1", "1")
            assert repo.get_meta("k1") == "1"
            assert repo.get_meta("missing", "d") == "d"
        finally:
            repo.close()

    def test_unused_meta_keys_not_written(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            keys = {row["key"] for row in repo._query("SELECT key FROM meta")}
            assert "schema_version" not in keys
            assert "fts_enabled" not in keys
        finally:
            repo.close()

    def test_stats_counts_by_scope(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            now = time.time()
            for i in range(2):
                repo.upsert_memory(_memory(f"m{i}", content=f"c{i}",
                                           created_at=now + i, last_accessed=now + i))
            repo.upsert_memory(_memory("mx", scope="other"))
            repo.upsert_impression("s1", "张三", 0.8, "a", now)
            repo.upsert_session(Session(id="s", scope_id="s1", topic="t",
                                        created_at=now, updated_at=now))
            e1 = repo.get_or_create_element("s1", "张三", "person", now)
            e2 = repo.get_or_create_element("s1", "李四", "person", now)
            repo.upsert_connection(e1.id, e2.id, "朋友", now)
            st = repo.stats("s1")
            assert st == {"memories": 2, "elements": 2, "connections": 1,
                          "impressions": 1, "sessions": 1}
            assert repo.stats()["memories"] == 3
        finally:
            repo.close()


def test_get_element_by_name_is_scoped(tmp_path):
    repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
    try:
        elem = repo.get_or_create_element("s1", "张三", "person", 1.0)
        assert repo.get_element_by_name("s1", "张三").id == elem.id
        assert repo.get_element_by_name("s2", "张三") is None
        assert repo.get_element_by_name("s1", "不存在") is None
    finally:
        repo.close()
