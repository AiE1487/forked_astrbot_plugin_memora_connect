"""
Phase 3 测试：application 层（ingest 触发逻辑 / formation 落库 / recall 三策略）。
"""

import asyncio
import json
import math
import struct
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(
    [
        "storage.repository",
        "domain.models",
        "domain.prompts",
        "application.ingest",
        "application.formation",
        "application.recall",
        "application.visualization",
        "web.api",
    ]
)
repo_mod = mods["memora.storage.repository"]
ingest_mod = mods["memora.application.ingest"]
formation_mod = mods["memora.application.formation"]
recall_mod = mods["memora.application.recall"]
api_mod = mods["memora.web.api"]
models = mods["memora.domain.models"]


def _repo(tmp_path):
    return repo_mod.MemoryRepository(str(tmp_path / "t.db"))


class TestIngest:
    def test_blocked_by_exclude_keywords(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            ing = ingest_mod.IngestService(repo, exclude_keywords=["广告", "群发"])
            assert ing.is_blocked("帮我发广告赚钱") is True
            assert ing.is_blocked("今天天气不错") is False
            assert ing.is_blocked("") is False
        finally:
            repo.close()

    def test_threshold_triggers_flush(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            ing = ingest_mod.IngestService(repo, flush_threshold=3)
            assert ing.accept("s1", "一", "u1", "甲", ts=1.0) is False
            assert ing.accept("s1", "二", "u1", "甲", ts=2.0) is False
            assert ing.accept("s1", "三", "u1", "甲", ts=3.0) is True
            assert repo.count_raw("s1") == 3
            # 达到阈值后持续返回 True，由 main 的 in-flight 标记去重
            assert ing.accept("s1", "四", "u1", "甲", ts=4.0) is True
            assert ing.accept("s1", "五", "u1", "甲", ts=5.0) is True
            # 空内容不计数
            assert ing.accept("s1", "  ", "u1", "甲") is False
        finally:
            repo.close()

    def test_idle_flush_scope(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            ing = ingest_mod.IngestService(repo, idle_seconds=60)
            now = time.time()
            ing.accept("s1", "你好", "u1", "甲", ts=now - 120)
            ing.accept("s2", "在吗", "u2", "乙", ts=now)
            due = ing.scopes_due_flush(now)
            assert "s1" in due and "s2" not in due
            ing.mark_flushed("s1", now)
            assert ing.scopes_due_flush(now) == []
        finally:
            repo.close()

    def test_idle_flush_survives_restart(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            ing1 = ingest_mod.IngestService(repo, idle_seconds=60)
            ing1.accept("s1", "旧消息", "u1", "甲", ts=now - 120)
            # 模拟重启：新实例内存 _last_activity 为空
            ing2 = ingest_mod.IngestService(repo, idle_seconds=60)
            assert "s1" in ing2.scopes_due_flush(now)
            ing2.mark_flushed("s1", now)
            assert ing2.scopes_due_flush(now) == []
        finally:
            repo.close()


def _canned_analysis(session_id="", status="completed", rounds=2):
    return {
        "sessions": [
            {
                "session_id": session_id,
                "topic": "周末火锅",
                "status": status,
                "new_message_indices": [1, 2],
                "rounds": rounds,
                "keywords": ["火锅", "周末"],
                "emotion": "开心",
                "summary": "大家讨论周末吃火锅" if status == "completed" else "",
                "memory": {
                    "confidence": 0.9,
                    "strength": "high",
                    "details": "周六晚上",
                    "emotion": "期待",
                    "participants": ["张三"],
                    "location": "火锅店",
                    "tags": ["聚餐"],
                    "content": "张三约用户周六去火锅店聚餐",
                },
                "elements": [
                    {"name": "张三", "category": "person", "role": "subject"},
                    {"name": "火锅店", "category": "place", "role": "location"},
                ],
                "relations": [{"from": "张三", "to": "火锅店", "relation": "常去"}],
                "impression": {"person": "张三", "summary": "热情爱组局", "score_delta": 0.1},
            }
        ]
    }


class TestFormation:
    def _make(self, tmp_path, response_text):
        repo = _repo(tmp_path)
        calls: list[str] = []

        async def ask(prompt: str) -> str:
            calls.append(prompt)
            return response_text

        svc = formation_mod.FormationService(
            repo, ask, max_session_rounds=5, recent_completed_count=5, history_count=24
        )
        return repo, svc, calls

    def test_full_flush_pipeline(self, tmp_path):
        repo, svc, _ = self._make(
            tmp_path, "分析结果如下：\n" + json.dumps(_canned_analysis(), ensure_ascii=False)
        )
        async def run():
            now = time.time()
            repo.append_raw("g1", "周六去吃火锅吗", "u1", "张三", now - 60)
            repo.append_raw("g1", "好啊走起", "u2", "李四", now - 30)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        assert stats["messages"] == 2
        assert stats["sessions"] == 1 and stats["memories"] == 1
        assert stats["elements"] == 2 and stats["relations"] == 1
        assert stats["impressions"] == 1

        # 记忆落库：strength=high→0.85，participants 合并
        mems = repo.list_memories("g1")
        assert len(mems) == 1
        assert mems[0].content == "张三约用户周六去火锅店聚餐"
        assert abs(mems[0].strength - 0.85) < 1e-9
        assert set(mems[0].participants) == {"张三"}

        # 会话 completed 落库
        sessions = repo.list_sessions("g1", status="completed")
        assert len(sessions) == 1 and sessions[0].topic == "周末火锅"

        # 要素 + 链接 + 关系
        elems = {e.name: e for e in repo.list_elements("g1")}
        assert set(elems) == {"张三", "火锅店"}
        assert elems["张三"].category == "person"
        links = repo.get_memory_elements(mems[0].id)
        assert {(e.name, r) for e, r in links} == {("张三", "subject"), ("火锅店", "location")}
        conns = repo.list_connections("g1")
        assert len(conns) == 1 and conns[0]["relation"] == "常去"

        # 印象：0.5 + 0.1，summary 覆盖
        imp = repo.get_impression("g1", "张三")
        assert abs(imp.score - 0.6) < 1e-9 and imp.summary == "热情爱组局"

        # 缓冲已清空
        assert repo.count_raw("g1") == 0
        repo.close()

    def test_parse_failure_retries_then_gives_up(self, tmp_path):
        repo, svc, calls = self._make(tmp_path, "这不是 JSON")

        async def run():
            repo.append_raw("g1", "消息", "u1", "甲", 1.0)
            return await svc.flush_scope("g1", time.time())

        stats = asyncio.run(run())
        assert stats.get("error") == "parse_failed"
        assert len(calls) == 2  # 重试一次
        # 失败时不清缓冲（下次再试）
        assert repo.count_raw("g1") == 1
        repo.close()

    def test_ongoing_session_and_force_complete(self, tmp_path):
        payload = _canned_analysis(status="ongoing", rounds=5)
        payload["sessions"][0]["memory"]["content"] = "用户喜欢火锅"
        repo, svc, calls = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))

        async def run():
            now = time.time()
            repo.append_raw("g1", "聊啥呢", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        sessions = repo.list_sessions("g1")
        assert len(sessions) == 1
        # rounds=5 ≥ max_session_rounds=5 → 强制 completed，并应生成记忆
        assert sessions[0].status == "completed"
        assert stats["memories"] == 1
        assert [m.content for m in repo.list_memories("g1")] == ["用户喜欢火锅"]
        # prompt 中说明 max_session_rounds 规则
        assert "max_session_rounds" in calls[0] and "当前为 5" in calls[0]
        repo.close()

    def test_completed_status_with_whitespace_generates_memory(self, tmp_path):
        payload = _canned_analysis(status=" completed ", rounds=2)
        payload["sessions"][0]["memory"]["content"] = "用户喜欢火锅"
        repo, svc, _ = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))

        async def run():
            now = time.time()
            repo.append_raw("g1", "聊啥呢", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        sessions = repo.list_sessions("g1")
        assert len(sessions) == 1 and sessions[0].status == "completed"
        assert stats["memories"] == 1
        assert [m.content for m in repo.list_memories("g1")] == ["用户喜欢火锅"]
        repo.close()

    def test_malformed_llm_fields_are_normalized(self, tmp_path):
        payload = {
            "sessions": [
                {
                    "session_id": "",
                    "topic": "坏字段会话",
                    "status": "completed",
                    "rounds": 1,
                    "keywords": 123,
                    "emotion": "",
                    "summary": "坏字段摘要",
                    "memory": {
                        "content": "坏字段但有效的记忆",
                        "participants": 123,
                        "confidence": 0.9,
                        "strength": "normal",
                    },
                    "elements": "not-list",
                    "relations": 123,
                },
                {
                    "session_id": "",
                    "topic": "正常会话",
                    "status": "completed",
                    "rounds": 1,
                    "keywords": "a，b",
                    "emotion": "",
                    "summary": "正常摘要",
                    "memory": {
                        "content": "正常会话记忆",
                        "participants": "张三,李四",
                        "confidence": 0.9,
                        "strength": "normal",
                    },
                    "elements": [
                        {"name": "张三", "category": "person", "role": "subject"}
                    ],
                    "relations": [],
                },
            ]
        }
        repo, svc, _ = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))

        async def run():
            now = time.time()
            repo.append_raw("g1", "消息", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        assert stats["sessions"] == 2
        assert stats["memories"] == 2
        sessions = {s.topic: s for s in repo.list_sessions("g1")}
        assert set(sessions) == {"坏字段会话", "正常会话"}
        assert sessions["坏字段会话"].keywords == []
        assert sessions["正常会话"].keywords == ["a", "b"]
        mems = {m.content: m for m in repo.list_memories("g1")}
        assert set(mems) == {"坏字段但有效的记忆", "正常会话记忆"}
        assert mems["坏字段但有效的记忆"].participants == []
        assert mems["正常会话记忆"].participants == ["张三", "李四"]
        assert stats["elements"] == 1 and stats["relations"] == 0
        assert repo.count_raw("g1") == 0
        repo.close()

    def test_existing_session_keywords_empty_keeps_old(self, tmp_path):
        repo = _repo(tmp_path)
        now = time.time()
        repo.upsert_session(
            models.Session(
                id="s_exist",
                scope_id="g1",
                topic="旧话题",
                status="ongoing",
                rounds=1,
                keywords=["旧a", "旧b"],
                created_at=now,
                updated_at=now,
            )
        )
        current: dict = {}

        async def ask(prompt: str) -> str:
            return json.dumps(current["payload"], ensure_ascii=False)

        svc = formation_mod.FormationService(repo, ask, max_session_rounds=5)

        async def run():
            async def flush(session_payload, ts):
                current["payload"] = {"sessions": [session_payload]}
                repo.append_raw("g1", "消息", "u1", "甲", ts)
                await svc.flush_scope("g1", ts)

            base = {
                "session_id": "s_exist",
                "topic": "旧话题",
                "status": "ongoing",
                "rounds": 1,
            }
            await flush({**base, "keywords": ""}, now + 1)
            assert repo.get_session("s_exist").keywords == ["旧a", "旧b"]
            await flush({**base, "keywords": 123}, now + 2)
            assert repo.get_session("s_exist").keywords == ["旧a", "旧b"]
            await flush(base, now + 3)
            assert repo.get_session("s_exist").keywords == ["旧a", "旧b"]
            await flush({**base, "keywords": "新a,新b"}, now + 4)
            assert repo.get_session("s_exist").keywords == ["新a", "新b"]

        try:
            asyncio.run(run())
        finally:
            repo.close()

    def test_one_bad_session_does_not_abort_others(self, tmp_path, monkeypatch):
        payload = {
            "sessions": [
                {
                    "topic": "第一条",
                    "status": "completed",
                    "rounds": 1,
                    "summary": "第一条摘要",
                    "memory": {
                        "content": "第一条记忆",
                        "confidence": 0.9,
                        "strength": "normal",
                    },
                    "elements": [],
                    "relations": [],
                },
                {
                    "topic": "第二条",
                    "status": "completed",
                    "rounds": 1,
                    "summary": "第二条摘要",
                    "memory": {
                        "content": "第二条记忆",
                        "confidence": 0.9,
                        "strength": "normal",
                    },
                    "elements": [],
                    "relations": [],
                },
            ]
        }
        repo, svc, _ = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))
        orig = svc._apply_memory
        call_count = {"n": 0}

        def flaky(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("boom")
            return orig(*args, **kwargs)

        monkeypatch.setattr(svc, "_apply_memory", flaky)

        async def run():
            now = time.time()
            repo.append_raw("g1", "消息", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        assert call_count["n"] == 2
        assert stats["memories"] == 1
        assert [m.content for m in repo.list_memories("g1")] == ["第二条记忆"]
        assert repo.count_raw("g1") == 0
        repo.close()

    def test_completed_session_cannot_revive(self, tmp_path):
        repo, svc, _ = self._make(tmp_path, json.dumps(_canned_analysis(), ensure_ascii=False))
        now = time.time()

        async def run():
            repo.append_raw("g1", "再来一条", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        asyncio.run(run())
        done_id = repo.list_sessions("g1", status="completed")[0].id

        # 用同一个 session_id 再次提交 → 视为新会话
        repo2_payload = _canned_analysis(session_id=done_id, status="ongoing", rounds=1)
        async def ask2(prompt):
            return json.dumps(repo2_payload, ensure_ascii=False)
        svc2 = formation_mod.FormationService(repo, ask2, max_session_rounds=5)
        async def run2():
            repo.append_raw("g1", "复活吧", "u1", "甲", now + 10)
            return await svc2.flush_scope("g1", now + 10)

        asyncio.run(run2())
        sessions = repo.list_sessions("g1")
        statuses = sorted(s.status for s in sessions)
        assert statuses == ["completed", "ongoing"]
        repo.close()

    def test_relation_with_unknown_names_dropped(self, tmp_path):
        payload = _canned_analysis()
        payload["sessions"][0]["relations"] = [
            {"from": "张三", "to": "路人甲", "relation": "认识"}
        ]
        repo, svc, _ = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))

        async def run():
            repo.append_raw("g1", "聊", "u1", "甲", 1.0)
            return await svc.flush_scope("g1", time.time())

        stats = asyncio.run(run())
        assert stats["relations"] == 0
        assert repo.list_connections("g1") == []
        # 路人甲 不会被凭空创建
        assert {e.name for e in repo.list_elements("g1")} == {"张三", "火锅店"}
        repo.close()

    def test_flush_keeps_message_arrived_during_llm(self, tmp_path):
        repo = _repo(tmp_path)
        calls: list[str] = []

        async def ask(prompt: str) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                repo.append_raw("g1", "并发到达的新消息", "u2", "李四", time.time())
            return json.dumps(_canned_analysis(), ensure_ascii=False)

        svc = formation_mod.FormationService(repo, ask, history_count=24)

        async def run():
            now = time.time()
            repo.append_raw("g1", "原消息", "u1", "张三", now - 10)
            first = await svc.flush_scope("g1", now)
            assert first["messages"] == 1
            assert "原消息" in calls[0]
            assert "并发到达的新消息" not in calls[0]
            assert first["raw_remaining"] == 1
            remaining = repo.list_raw("g1")
            assert [r["content"] for r in remaining] == ["并发到达的新消息"]
            second = await svc.flush_scope("g1", now + 1)
            assert second["messages"] == 1
            assert "并发到达的新消息" in calls[1]
            assert second["raw_remaining"] == 0
            assert repo.count_raw("g1") == 0

        try:
            asyncio.run(run())
        finally:
            repo.close()

    def test_flush_keeps_messages_beyond_history_count(self, tmp_path):
        repo = _repo(tmp_path)
        calls: list[str] = []

        async def ask(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(_canned_analysis(), ensure_ascii=False)

        svc = formation_mod.FormationService(repo, ask, history_count=2)

        async def run():
            now = time.time()
            for i in range(1, 6):
                repo.append_raw("g1", f"消息{i}", "u1", "甲", now + i)
            first = await svc.flush_scope("g1", now + 10)
            assert first["messages"] == 2
            assert "消息4" in calls[0] and "消息5" in calls[0]
            assert "消息1" not in calls[0]
            assert "消息2" not in calls[0]
            assert "消息3" not in calls[0]
            assert first["raw_remaining"] == 3
            assert first["backlog"] is True
            guard = 0
            while repo.count_raw("g1") > 0 and guard < 10:
                await svc.flush_scope("g1", now + 20 + guard)
                guard += 1
            assert guard == 2
            assert len(calls) == 3
            combined = "\n".join(calls)
            for i in range(1, 6):
                assert f"消息{i}" in combined
            assert repo.count_raw("g1") == 0

        try:
            asyncio.run(run())
        finally:
            repo.close()

    def test_build_prompt_awaits_async_persona(self, tmp_path):
        repo = _repo(tmp_path)
        prompts: list[str] = []

        async def ask(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"sessions": []}, ensure_ascii=False)

        async def async_persona() -> str:
            return "测试人格"

        def sync_persona() -> str:
            return "同步人格"

        async def run():
            now = time.time()
            svc = formation_mod.FormationService(repo, ask, persona_fn=async_persona)
            repo.append_raw("g1", "异步人格消息", "u1", "甲", now)
            await svc.flush_scope("g1", now)
            assert "测试人格" in prompts[0]
            svc2 = formation_mod.FormationService(repo, ask, persona_fn=sync_persona)
            repo.append_raw("g1", "同步人格消息", "u1", "甲", now + 1)
            await svc2.flush_scope("g1", now + 1)
            assert "同步人格" in prompts[1]

        try:
            asyncio.run(run())
        finally:
            repo.close()

    def test_recent_completed_count_over_five(self, tmp_path):
        repo = _repo(tmp_path)
        prompts: list[str] = []

        async def ask(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"sessions": []}, ensure_ascii=False)

        svc = formation_mod.FormationService(repo, ask, recent_completed_count=7)
        now = time.time()
        try:
            for i in range(7):
                repo.upsert_session(
                    models.Session(
                        id=f"s{i}",
                        scope_id="g1",
                        topic=f"话题{i}",
                        status="completed",
                        rounds=1,
                        summary=f"COMPLETED-MARKER-{i}",
                        created_at=now - 100 + i,
                        updated_at=now + i,
                    )
                )

            async def run():
                repo.append_raw("g1", "新消息", "u1", "甲", now + 10)
                return await svc.flush_scope("g1", now + 10)

            asyncio.run(run())
            assert len(prompts) == 1
            # 最新在最前：updated_at 最大的 s6 必须进 prompt，且 7 条全部保留
            assert "COMPLETED-MARKER-6" in prompts[0]
            for i in range(7):
                assert f"COMPLETED-MARKER-{i}" in prompts[0]
        finally:
            repo.close()

    def test_formation_impression_creates_person_element(self, tmp_path):
        payload = {
            "sessions": [
                {
                    "topic": "老李",
                    "status": "ongoing",
                    "rounds": 1,
                    "summary": "",
                    "elements": [],
                    "relations": [],
                    "impression": {
                        "person": "老李",
                        "summary": "靠谱",
                        "score_delta": 0.1,
                    },
                }
            ]
        }
        repo, svc, _ = self._make(tmp_path, json.dumps(payload, ensure_ascii=False))

        async def run():
            now = time.time()
            repo.append_raw("g1", "老李人不错", "u1", "甲", now)
            return await svc.flush_scope("g1", now)

        stats = asyncio.run(run())
        try:
            assert stats["impressions"] == 1
            elems = {e.name: e for e in repo.list_elements("g1")}
            assert "老李" in elems
            assert elems["老李"].category == "person"
            imp = repo.get_impression("g1", "老李")
            assert imp is not None and imp.summary == "靠谱"
            assert abs(imp.score - 0.6) < 1e-9
        finally:
            repo.close()

    def test_chinese_or_invalid_category_does_not_downgrade_existing_element(self, tmp_path):
        repo = _repo(tmp_path)
        now = time.time()
        repo.get_or_create_element("g1", "张三", "person", now)
        prompts: list[str] = []
        payload: dict = {}

        async def ask(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps(payload, ensure_ascii=False)

        svc = formation_mod.FormationService(repo, ask)

        async def run():
            payload.clear()
            payload.update(
                {
                    "sessions": [
                        {
                            "topic": "中文类别",
                            "status": "ongoing",
                            "rounds": 1,
                            "elements": [
                                {"name": "张三", "category": "人物", "role": "subject"},
                                {"name": "旧书", "category": "物品", "role": "object"},
                            ],
                        }
                    ]
                }
            )
            repo.append_raw("g1", "消息一", "u1", "甲", now)
            await svc.flush_scope("g1", now)

            payload.clear()
            payload.update(
                {
                    "sessions": [
                        {
                            "topic": "非法类别",
                            "status": "ongoing",
                            "rounds": 1,
                            "elements": [
                                {"name": "张三", "category": "外星人", "role": "subject"},
                                {"name": "未知实体", "category": "外星人", "role": "object"},
                            ],
                        }
                    ]
                }
            )
            repo.append_raw("g1", "消息二", "u1", "甲", now + 1)
            await svc.flush_scope("g1", now + 1)

        try:
            asyncio.run(run())
            elems = {e.name: e for e in repo.list_elements("g1")}
            assert elems["张三"].category == "person"
            assert elems["旧书"].category == "object"
            assert elems["未知实体"].category == "trait"
            assert "- person: 张三" in prompts[0]
            assert "- 人物: 张三" not in prompts[0]
        finally:
            repo.close()


class TestRecall:
    def _prepare(self, repo):
        now = time.time()
        m1 = models.Memory(id="m1", scope_id="g1", content="我们上周去了火锅店吃大餐",
                           created_at=now, last_accessed=now)
        m2 = models.Memory(id="m2", scope_id="g1", content="小明说喜欢看电影",
                           created_at=now, last_accessed=now)
        for m in (m1, m2):
            repo.upsert_memory(m)
        elem_hotpot = repo.get_or_create_element("g1", "火锅店", "place", now)
        elem_movie = repo.get_or_create_element("g1", "电影", "action", now)
        elem_person = repo.get_or_create_element("g1", "小明", "person", now)
        repo.link_memory_element("m1", elem_hotpot.id, "location")
        repo.link_memory_element("m2", elem_movie.id, "object")
        repo.link_memory_element("m2", elem_person.id, "subject")
        repo.upsert_connection(elem_person.id, elem_hotpot.id, "常去", now)
        return now, elem_hotpot, elem_movie, elem_person

    def test_keyword_recall_via_fts(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now, *_ = self._prepare(repo)
            svc = recall_mod.RecallService(repo, weights={"kw": 1.0, "emb": 0, "graph": 0},
                                           threshold=0.1, max_injected=5)
            fused = asyncio.run(svc.recall("g1", "火锅店那次真开心", now))
            assert [c.memory.id for c in fused] == ["m1"]
        finally:
            repo.close()

    def test_recall_after_reopen_uses_fts(self, tmp_path):
        db_path = str(tmp_path / "t.db")
        now = time.time()
        repo = repo_mod.MemoryRepository(db_path)
        try:
            repo.upsert_memory(
                models.Memory(id="m1", scope_id="s1", content="我们一起去了电影院",
                              created_at=now, last_accessed=now)
            )
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
        finally:
            repo.close()
        repo = repo_mod.MemoryRepository(db_path)
        try:
            assert repo.fts_enabled is True
            assert repo.ids_from_fts('"电影院"', "s1") == ["m1"]
            svc = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.1, max_injected=5,
            )
            fused = asyncio.run(svc.recall("s1", "电影院", now + 1))
            assert [c.memory.id for c in fused] == ["m1"]
        finally:
            repo.close()

    def test_graph_recall_direct_and_neighbor(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now, *_ = self._prepare(repo)
            svc = recall_mod.RecallService(repo, weights={"kw": 0, "emb": 0, "graph": 1.0},
                                           threshold=0.1, max_injected=5)
            # 提及 小明 → 直挂 m2(1.0)；邻居 火锅店 → m1(0.5)
            fused = asyncio.run(svc.recall("g1", "小明最近怎么样", now))
            scores = {c.memory.id: c.graph_score for c in fused}
            assert scores.get("m2") == 1.0
            assert scores.get("m1") == 0.5
        finally:
            repo.close()

    def test_threshold_filters_all(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now, *_ = self._prepare(repo)
            svc = recall_mod.RecallService(repo, weights={"kw": 1.0}, threshold=0.99)
            assert asyncio.run(svc.recall("g1", "完全不相关的天文话题", now)) == []
        finally:
            repo.close()

    def test_injection_assembly(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now, *_ = self._prepare(repo)
            repo.upsert_impression("g1", "小明", 0.8, "话痨但靠谱", now)
            repo.upsert_session(models.Session(id="s1", scope_id="g1", topic="周末计划",
                                               status="ongoing", created_at=now, updated_at=now))
            svc = recall_mod.RecallService(repo, weights={"kw": 1.0}, threshold=0.05)
            text = asyncio.run(svc.build_injection("g1", "火锅店", "张三", now))
            assert "【人物印象】" in text and "话痨但靠谱" in text and "很高" in text
            assert "【当前话题】周末计划" in text
            assert "【相关记忆】" in text and "火锅店" in text
        finally:
            repo.close()

    def test_embedding_missing_numpy_keeps_keyword_results(self, tmp_path, monkeypatch):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            repo.upsert_memory(models.Memory(
                id="m1", scope_id="g1", content="我们上周去了火锅店吃大餐",
                created_at=now, last_accessed=now,
            ))
            monkeypatch.setitem(sys.modules, "numpy", None)

            async def embed(query):
                return [1.0, 0.0]

            svc = recall_mod.RecallService(
                repo,
                weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.1,
                enable_embedding=True,
                embed_fn=embed,
            )
            fused = asyncio.run(svc.recall("g1", "火锅店", now))
            assert [c.memory.id for c in fused] == ["m1"]
        finally:
            repo.close()

    def test_embedding_dimension_mismatch_is_skipped(self, tmp_path, monkeypatch):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            repo.upsert_memory(models.Memory(
                id="m1", scope_id="g1", content="我们上周去了火锅店吃大餐",
                embedding=struct.pack("<3f", 1.0, 0.0, 0.0),
                created_at=now, last_accessed=now,
            ))

            class _Arr(list):
                @property
                def size(self):
                    return len(self)

            def _asarray(value, dtype=None):
                return _Arr(float(v) for v in value)

            def _norm(vec):
                return math.sqrt(sum(float(v) * float(v) for v in vec))

            def _dot(a, b):
                if len(a) != len(b):
                    raise ValueError("shapes not aligned")
                return sum(float(x) * float(y) for x, y in zip(a, b))

            fake_np = types.ModuleType("numpy")
            fake_np.float32 = "float32"
            fake_np.asarray = _asarray
            fake_np.frombuffer = lambda buf, dtype=None: _Arr(struct.unpack("<3f", buf))
            fake_np.linalg = types.SimpleNamespace(norm=_norm)
            fake_np.dot = _dot
            monkeypatch.setitem(sys.modules, "numpy", fake_np)

            async def embed(query):
                return [1.0, 0.0, 0.0, 0.0]

            svc = recall_mod.RecallService(
                repo,
                weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.1,
                enable_embedding=True,
                embed_fn=embed,
            )
            fused = asyncio.run(svc.recall("g1", "火锅店", now))
            assert [c.memory.id for c in fused] == ["m1"]
        finally:
            repo.close()

    def test_ascii_query_case_insensitive(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            contents = {"m_cat": "Cat food", "m_world": "WORLD peace", "m_hi": "Hi there"}
            for mid, content in contents.items():
                repo.upsert_memory(models.Memory(
                    id=mid, scope_id="g1", content=content,
                    created_at=now, last_accessed=now,
                ))
            svc = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0}, threshold=0.1
            )
            for query, expected in (("cat", "m_cat"), ("world", "m_world"), ("hi", "m_hi")):
                fused = asyncio.run(svc.recall("g1", query, now))
                assert [c.memory.id for c in fused] == [expected]
        finally:
            repo.close()

    def test_no_fts_falls_back_like_for_long_terms(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            repo.upsert_memory(models.Memory(
                id="m1", scope_id="g1", content="我们去了火锅店吃大餐",
                created_at=now, last_accessed=now,
            ))
            repo.upsert_memory(models.Memory(
                id="m2", scope_id="g1", content="learning Python daily",
                created_at=now, last_accessed=now,
            ))
            repo.fts_enabled = False
            svc = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0}, threshold=0.1
            )
            fused = asyncio.run(svc.recall("g1", "火锅店", now))
            assert [c.memory.id for c in fused] == ["m1"]
            fused_short = asyncio.run(svc.recall("g1", "火锅", now))
            assert [c.memory.id for c in fused_short] == ["m1"]
            fused_ascii = asyncio.run(svc.recall("g1", "Python", now))
            assert [c.memory.id for c in fused_ascii] == ["m2"]
        finally:
            repo.close()

    def test_keyword_search_ids_branches_and_web_recall_agree(self, tmp_path, monkeypatch):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            contents = {
                "m1": "周末去火锅店聚餐",
                "m2": "晚上看电影",
                "m3": "火锅店旁边有电影院",
            }
            for mid, content in contents.items():
                repo.upsert_memory(models.Memory(
                    id=mid, scope_id="g1", content=content,
                    created_at=now, last_accessed=now,
                ))
            query = "火锅店 电影"

            repo.fts_enabled = True
            ids_fts, terms_fts = recall_mod.keyword_search_ids(repo, "g1", query)
            repo.fts_enabled = False
            ids_like, terms_like = recall_mod.keyword_search_ids(repo, "g1", query)

            assert terms_fts == ["火锅店", "电影"]
            assert terms_like == ["火锅店", "电影"]
            assert set(ids_fts) == set(ids_like) == {"m1", "m2", "m3"}

            # recall 与 web 对同一查询命中 id 集合一致
            svc = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.05, max_injected=10,
            )
            fused = asyncio.run(svc.recall("g1", query, now))
            recall_ids = {c.memory.id for c in fused}

            api = api_mod.MemoryWebAPI(repo, context=None)
            monkeypatch.setattr(
                api_mod, "request",
                types.SimpleNamespace(args={"group_id": "g1", "q": query}),
            )
            monkeypatch.setattr(api_mod, "jsonify", lambda payload: payload)
            payload = asyncio.run(api.api_memories())
            web_ids = {m["id"] for m in payload["memories"]}
            assert web_ids == recall_ids == {"m1", "m2", "m3"}
        finally:
            repo.close()

    def test_zero_strength_is_not_recalled(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            repo.upsert_memory(models.Memory(
                id="m_zero", scope_id="g1", content="火锅店记忆",
                strength=0.0, created_at=now, last_accessed=now,
            ))
            svc = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0}, threshold=0.5
            )
            assert asyncio.run(svc.recall("g1", "火锅店", now)) == []
        finally:
            repo.close()

    def test_max_injected_over_five(self, tmp_path):
        repo = _repo(tmp_path)
        try:
            now = time.time()
            for i in range(8):
                repo.upsert_memory(models.Memory(
                    id=f"m{i}", scope_id="g1", content=f"火锅记忆{i}",
                    created_at=now, last_accessed=now,
                ))

            def _line_count(svc):
                text = asyncio.run(svc.build_injection("g1", "火锅", "", now))
                return len([ln for ln in text.splitlines() if "火锅记忆" in ln])

            svc8 = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.01, max_injected=8,
            )
            assert _line_count(svc8) == 8

            svc3 = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.01, max_injected=3,
            )
            assert _line_count(svc3) == 3

            svc_default = recall_mod.RecallService(
                repo, weights={"kw": 1.0, "emb": 0.0, "graph": 0.0}, threshold=0.01
            )
            assert _line_count(svc_default) == 5
        finally:
            repo.close()