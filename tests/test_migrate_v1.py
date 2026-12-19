"""
Phase 1 测试：v1 → v2 迁移（构造旧库 fixture，验证 scope 映射、印象记忆分流、
Imprint concept、open_topics 迁移、连接丢弃、幂等与备份）。
"""

import asyncio
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules  # noqa: E402

mods = load_plugin_modules(
    ["storage.repository", "storage.migrate_v1", "application.recall", "domain.models"]
)
repo_mod = mods["memora.storage.repository"]
migrate_mod = mods["memora.storage.migrate_v1"]
recall_mod = mods["memora.application.recall"]

LEGACY_DDL = """
CREATE TABLE elements (
    id TEXT PRIMARY KEY, name TEXT, category TEXT,
    group_id TEXT DEFAULT '', created_at REAL DEFAULT 0,
    last_accessed REAL DEFAULT 0, access_count INTEGER DEFAULT 0
);
CREATE TABLE concepts (id TEXT PRIMARY KEY, name TEXT, created_at REAL DEFAULT 0);
CREATE TABLE memories (
    id TEXT PRIMARY KEY, group_id TEXT DEFAULT '', content TEXT,
    details TEXT DEFAULT '', emotion TEXT DEFAULT '', strength REAL DEFAULT 1,
    confidence REAL DEFAULT 0.8, created_at REAL DEFAULT 0,
    last_accessed REAL DEFAULT 0, access_count INTEGER DEFAULT 0,
    participants TEXT DEFAULT '', tags TEXT DEFAULT '', concept_id TEXT DEFAULT ''
);
CREATE TABLE element_memories (
    memory_id TEXT, element_id TEXT, role TEXT DEFAULT '', detail TEXT DEFAULT ''
);
CREATE TABLE connections (
    from_element TEXT, to_element TEXT, strength REAL DEFAULT 0, updated_at REAL DEFAULT 0
);
CREATE TABLE open_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id TEXT UNIQUE NOT NULL,
    question TEXT NOT NULL,
    asker_id TEXT NOT NULL,
    asked_at REAL NOT NULL,
    context TEXT DEFAULT '',
    group_id TEXT DEFAULT '',
    resolved INTEGER DEFAULT 0
);
"""

LEGACY_MINIMAL_MEMORIES_DDL = """
CREATE TABLE memories (
    id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL,
    content TEXT NOT NULL,
    group_id TEXT DEFAULT '',
    created_at REAL NOT NULL,
    last_accessed REAL NOT NULL,
    access_count INTEGER DEFAULT 0,
    strength REAL DEFAULT 1.0
);
"""


def _legacy_conn(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_DDL)
    return conn


class TestMapScope:
    def test_cases(self):
        assert migrate_mod.map_scope("") == "default"
        assert migrate_mod.map_scope("pm:123") == "u:123"
        assert migrate_mod.map_scope("private:5") == "u:5"
        assert migrate_mod.map_scope("g1") == "g1"
        assert migrate_mod.map_scope("_x") == "x"


class TestDiscover:
    def test_discovers_dbs_skips_embeddings(self, tmp_path):
        (tmp_path / "memory.db").write_bytes(b"")
        (tmp_path / "memory_group_A.db").write_bytes(b"")
        (tmp_path / "memory.db_embeddings").write_bytes(b"")
        (tmp_path / "memory_embeddings.db").write_bytes(b"")
        (tmp_path / "memory_group_G1_embeddings.db").write_bytes(b"")
        (tmp_path / "memory_pre_element_migration_backup.db").write_bytes(b"")
        (tmp_path / "memory_group_G1_pre_element_migration_backup.db").write_bytes(b"")
        found = migrate_mod.discover_v1_dbs(str(tmp_path))
        assert {(Path(p).name, s) for p, s in found} == {
            ("memory.db", "column"),
            ("memory_group_A.db", "file:A"),
        }
        assert not any("embeddings" in p for p, _ in found)
        assert not any("pre_element_migration_backup" in p for p, _ in found)


def _populate_main_db(conn: sqlite3.Connection, now: float) -> None:
    conn.executemany(
        "INSERT INTO elements (id, name, category, group_id) VALUES (?,?,?,?)",
        [("e1", "张三", "person", ""), ("e2", "火锅", "object", "")],
    )
    conn.executemany(
        "INSERT INTO concepts (id, name) VALUES (?,?)",
        [("c1", "Imprint:g1:李四"), ("c2", "钓鱼，周末常去")],
    )
    conn.executemany(
        """INSERT INTO memories (id, group_id, content, details, emotion, strength,
               created_at, last_accessed, access_count, participants, tags, concept_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        [
            ("m1", "", "和张三吃了火锅", "", "", 1.0, now, now, 1, "", "", ""),
            ("m2", "", "张三人很靠谱", "", "印象", 0.8, now, now, 0, "", "", ""),
            ("m3", "", "聊到钓鱼", "", "", 0.9, now, now, 0, "", "", "c2"),
        ],
    )
    conn.executemany(
        "INSERT INTO element_memories (memory_id, element_id, role) VALUES (?,?,?)",
        [("m1", "e1", "subject"), ("m1", "e2", ""),
         ("m2", "e1", "impression")],
    )
    conn.execute(
        "INSERT INTO connections (from_element, to_element, strength) VALUES ('e1','e2',1)"
    )
    conn.execute(
        """INSERT INTO open_topics
               (topic_id, question, asker_id, asked_at, context, group_id, resolved)
           VALUES (?,?,?,?,?,?,?)""",
        ("t1", "周末去哪玩", "u1", now, "待定", "g1", 0),
    )


class TestMigrate:
    def test_full_migration(self, tmp_path):
        now = time.time()
        main_db = tmp_path / "memory.db"
        conn = _legacy_conn(str(main_db))
        _populate_main_db(conn, now)
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            stats = migrate_mod.migrate_v1(str(tmp_path), repo)
            assert stats["dbs"] == 1

            # 普通记忆迁移（scope: group_id='' → default），要素链接保留
            m1 = repo.get_memory("m1")
            assert m1 is not None and m1.scope_id == "default"
            links = repo.get_memory_elements("m1")
            names = {e.name for e, _ in links}
            assert names == {"张三", "火锅"}

            # 印象记忆：emotion=印象 + role=impression → impressions 表，不再是记忆
            assert repo.get_memory("m2") is None
            imp = repo.get_impression("default", "张三")
            assert imp is not None and imp.score == 0.8
            assert imp.summary == "张三人很靠谱"

            # concept 链接的记忆仍保留；Imprint concept → person element + 默认印象
            assert repo.get_memory("m3") is not None
            imp2 = repo.get_impression("g1", "李四")
            assert imp2 is not None and imp2.score == 0.5

            # trait concept → element（取主要名）
            trait = [e for e in repo.list_elements("default") if e.name == "钓鱼"]
            assert len(trait) == 1 and trait[0].category == "trait"

            # 旧 connections 丢弃
            assert repo.list_connections("default") == []

            # open_topics → sessions(open_question)
            sessions = repo.list_sessions("g1")
            assert len(sessions) == 1 and sessions[0].status == "open_question"
            assert sessions[0].id == "ot_t1"
            assert sessions[0].topic == "周末去哪玩"
            assert sessions[0].summary == "待定"

            # 备份文件生成 + 幂等标记
            assert (tmp_path / "memory.db.v1_backup").exists()
            assert repo.get_meta("v1_migrated") == "1"
            assert repo.get_meta("v1_migrated_at") == ""

            # 幂等：二次运行不再迁移
            stats2 = migrate_mod.migrate_v1(str(tmp_path), repo)
            assert stats2 == {"dbs": 0, "memories": 0, "impressions": 0, "sessions": 0}
        finally:
            repo.close()

    def test_group_db_scope_from_filename(self, tmp_path):
        now = time.time()
        group_db = tmp_path / "memory_group_G1.db"
        conn = _legacy_conn(str(group_db))
        conn.execute(
            """INSERT INTO memories (id, group_id, content, strength,
                   created_at, last_accessed, participants, tags)
               VALUES ('gm1', 'whatever', '群里的记忆', 1.0, ?, ?, '王五,赵六', '工作')""",
            (now, now),
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            stats = migrate_mod.migrate_v1(str(tmp_path), repo)
            assert stats["memories"] == 1
            m = repo.get_memory("gm1")
            assert m is not None
            # 文件名优先于列值；participants/tags 合并进 participants
            assert m.scope_id == "G1"
            assert m.participants == ["王五", "赵六", "工作"]
        finally:
            repo.close()

    def test_expired_open_topics_dropped(self, tmp_path):
        now = time.time()
        stale = now - 30 * 86400
        group_db = tmp_path / "memory_group_G9.db"
        conn = _legacy_conn(str(group_db))
        conn.executemany(
            """INSERT INTO open_topics
                   (topic_id, question, asker_id, asked_at, context, group_id, resolved)
               VALUES (?,?,?,?,?,?,?)""",
            [
                ("old1", "过期话题", "u1", stale, "", "", 0),
                ("new1", "新鲜话题", "u1", now, "", "", 0),
            ],
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            stats = migrate_mod.migrate_v1(str(tmp_path), repo, retention_days=7)
            assert stats["sessions"] == 1
            assert repo.list_sessions("G9")[0].topic == "新鲜话题"
        finally:
            repo.close()

    def test_open_topics_real_v1_columns(self, tmp_path):
        now = time.time()
        conn = _legacy_conn(str(tmp_path / "memory.db"))
        conn.executemany(
            """INSERT INTO open_topics
                   (topic_id, question, asker_id, asked_at, context, group_id, resolved)
               VALUES (?,?,?,?,?,?,?)""",
            [
                ("t1", "周末去哪玩", "u1", now, "待定中", "G2", 0),
                ("t2", "已解决的问题", "u1", now, "已解决", "G2", 1),
            ],
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            migrate_mod.migrate_v1(str(tmp_path), repo)
            sessions = repo.list_sessions("G2")
            assert len(sessions) == 1
            s = sessions[0]
            assert s.id == "ot_t1"
            assert s.topic == "周末去哪玩"
            assert s.summary == "待定中"
            assert s.status == "open_question"
            assert s.created_at == now
            assert s.updated_at == now
            assert repo.get_session("ot_t2") is None
        finally:
            repo.close()

    def test_cross_scope_links_isolated(self, tmp_path):
        now = time.time()
        conn = _legacy_conn(str(tmp_path / "memory.db"))
        conn.execute(
            "INSERT INTO concepts (id, name) VALUES (?,?)", ("c1", "钓鱼")
        )
        conn.execute(
            """INSERT INTO elements (id, name, category, group_id)
               VALUES (?,?,?,?)""",
            ("e1", "张三", "person", ""),
        )
        conn.execute(
            """INSERT INTO memories (id, group_id, content, details, emotion, strength,
                   created_at, last_accessed, access_count, participants, tags, concept_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("m1", "G1", "群G1里张三去钓鱼了", "", "", 1.0, now, now, 1, "", "", "c1"),
        )
        conn.execute(
            "INSERT INTO element_memories (memory_id, element_id, role) VALUES (?,?,?)",
            ("m1", "e1", "subject"),
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            migrate_mod.migrate_v1(str(tmp_path), repo)
            m1 = repo.get_memory("m1")
            assert m1 is not None and m1.scope_id == "G1"
            links = repo.get_memory_elements("m1")
            assert links and all(e.scope_id == "G1" for e, _ in links)
            assert {e.name for e, _ in links} == {"张三", "钓鱼"}
            # 普通 concept 不再预建到 default scope
            assert all(e.name != "钓鱼" for e in repo.list_elements("default"))

            svc = recall_mod.RecallService(
                repo, weights={"kw": 0.0, "emb": 0.0, "graph": 1.0},
                threshold=0.1, max_injected=5,
            )
            assert asyncio.run(svc.recall("default", "钓鱼", now)) == []
            fused = asyncio.run(svc.recall("G1", "钓鱼", now))
            assert [c.memory.id for c in fused] == ["m1"]
        finally:
            repo.close()

    def test_zero_strength_impression_migrates_as_zero(self, tmp_path):
        now = time.time()
        conn = _legacy_conn(str(tmp_path / "memory.db"))
        conn.execute(
            """INSERT INTO elements (id, name, category, group_id)
               VALUES (?,?,?,?)""",
            ("e1", "张三", "person", ""),
        )
        conn.execute(
            """INSERT INTO memories (id, group_id, content, details, emotion, strength,
                   created_at, last_accessed, access_count, participants, tags, concept_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("m_imp", "", "印象为负", "", "印象", 0.0, now, now, 0, "", "", ""),
        )
        conn.execute(
            """INSERT INTO memories (id, group_id, content, details, emotion, strength,
                   created_at, last_accessed, access_count, participants, tags, concept_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("m_norm", "", "普通记忆", "", "", 0.0, now, now, 0, "", "", ""),
        )
        conn.execute(
            "INSERT INTO element_memories (memory_id, element_id, role) VALUES (?,?,?)",
            ("m_imp", "e1", "impression"),
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            migrate_mod.migrate_v1(str(tmp_path), repo)
            imp = repo.get_impression("default", "张三")
            assert imp is not None and imp.score == 0.0
            assert repo.get_memory("m_imp") is None
            m_norm = repo.get_memory("m_norm")
            assert m_norm is not None and m_norm.strength == 0.05
        finally:
            repo.close()

    def test_minimal_memories_missing_optional_columns(self, tmp_path):
        now = time.time()
        db_path = tmp_path / "memory.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(LEGACY_MINIMAL_MEMORIES_DDL)
        conn.execute(
            """INSERT INTO memories
                   (id, concept_id, content, group_id, created_at,
                    last_accessed, access_count, strength)
               VALUES (?,?,?,?,?,?,?,?)""",
            ("m1", "", "精简结构记忆", "", now, now, 1, 0.9),
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            stats = migrate_mod.migrate_v1(str(tmp_path), repo)
            assert stats["memories"] == 1
            m1 = repo.get_memory("m1")
            assert m1 is not None
            assert m1.details == ""
            assert m1.emotion == ""
            assert m1.scope_id == "default"
            assert repo.get_meta("v1_migrated") == "1"
        finally:
            repo.close()

    def test_imprint_with_colon_scopes(self, tmp_path):
        conn = _legacy_conn(str(tmp_path / "memory.db"))
        conn.executemany(
            "INSERT INTO concepts (id, name) VALUES (?,?)",
            [
                ("c1", "Imprint:pm:123:张三"),
                ("c2", "Imprint:private:456:李四"),
                ("c3", "Imprint:g1:王五"),
                ("c4", "Imprint::赵六"),
            ],
        )
        conn.commit()
        conn.close()

        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            migrate_mod.migrate_v1(str(tmp_path), repo)
            expected = [
                ("u:123", "张三"),
                ("u:456", "李四"),
                ("g1", "王五"),
                ("default", "赵六"),
            ]
            for scope, person in expected:
                imp = repo.get_impression(scope, person)
                assert imp is not None and imp.score == 0.5
                elems = repo.list_elements(scope)
                assert any(
                    e.name == person and e.category == "person" for e in elems
                )
            assert "pm" not in repo.list_scopes()
            assert "private" not in repo.list_scopes()
            all_names = {e.name for e in repo.list_elements()}
            assert "123:张三" not in all_names
            assert "456:李四" not in all_names
        finally:
            repo.close()

    def test_no_v1_dbs_is_noop(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "memora.db"))
        try:
            stats = migrate_mod.migrate_v1(str(tmp_path), repo)
            assert stats["dbs"] == 0
            assert repo.get_meta("v1_migrated") == "1"
        finally:
            repo.close()
