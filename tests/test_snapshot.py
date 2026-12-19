"""
基线行为快照：钉住当前生成提示词、注入文本、召回排序、仓储读取与图谱数据。

这是基线行为快照，禁止随重构随意改值；只有改造计划明确要求变更对应行为时，
才同步更新相应的期望值。
"""

from __future__ import annotations

import asyncio
import itertools
import math
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules([
    "storage.repository",
    "domain.models",
    "domain.scoring",
    "domain.prompts",
    "application.recall",
    "application.formation",
    "application.visualization",
])
repo_mod = mods["memora.storage.repository"]
models = mods["memora.domain.models"]
scoring = mods["memora.domain.scoring"]
prompts = mods["memora.domain.prompts"]
recall_mod = mods["memora.application.recall"]
formation = mods["memora.application.formation"]
visualization = mods["memora.application.visualization"]

NOW = 1_700_000_000.0


def _repo(tmp_path):
    """创建临时 SQLite 仓储（记得在 finally 中 close）。"""
    return repo_mod.MemoryRepository(str(tmp_path / "snap.db"))


def _mem(mid, content, **kw):
    """构造测试用 Memory，created_at/last_accessed 默认 NOW。"""
    defaults = {"scope_id": "g1", "created_at": NOW, "last_accessed": NOW}
    defaults.update(kw)
    return models.Memory(id=mid, content=content, **defaults)


# ---------------------------------------------------------------------------
# 生成提示词快照
# ---------------------------------------------------------------------------


def test_generation_prompt_exact_full():
    prompt = prompts.build_analysis_prompt(
        known_elements={"person": ["张三"], "place": ["火锅店"]},
        active_sessions=[
            {"id": "s1", "topic": "旅行", "rounds": 2, "summary": "计划中"}
        ],
        completed_summaries=["上周聊了工作"],
        messages=[
            {"seq": 1, "sender_name": "张三", "sender_id": "u1", "content": "周末去爬山"},
            {"seq": 2, "sender_name": "李四", "sender_id": "u2", "content": "好呀"},
        ],
        persona_text="傲娇猫娘",
        max_session_rounds=5,
        max_completed_sessions=5,
    )
    expected = """你是记忆整理模块。阅读下面的新消息与已知上下文，整理话题会话并产出结构化记忆。
当前人格设定（用于语言风格和对“我”的行为理解）：傲娇猫娘
已知要素（已存在的实体，优先复用同一名称，不要重复创建）：
- person: 张三
- place: 火锅店
进行中的会话：
- s1: 话题「旅行」（已 2 轮）摘要：计划中
最近已完成的会话摘要：
- 上周聊了工作
新消息（带索引）：
[1] 张三(u1): 周末去爬山
[2] 李四(u2): 好呀

输出：仅输出一个 JSON 对象，不要任何解释文字。JSON 格式：
{"sessions": [{
  "session_id": "沿用已有 id 或新建 s1",
  "topic": "话题简述",
  "status": "ongoing|completed",
  "new_message_indices": [上面消息的索引数字],
  "rounds": 本会话累计轮次(数字),
  "keywords": ["关键词"],
  "emotion": "情绪",
  "summary": "已完成会话才需要：一段摘要",
  "memory": {"confidence": 0-1, "strength": "high/normal/max",
             "details": "背景", "emotion": "情绪",
             "participants": ["人名"], "location": "地点",
             "tags": ["标签"], "content": "值得长期记住的内容",
             "user_opinion": "用户观点", "assistant_opinion": "助手观点"},
  "elements": [{"name": "实体名", "category": "person|object|place|action|trait",
                "role": "与记忆的角色关系"}],
  "relations": [{"from": "实体A", "to": "实体B", "relation": "关系短语"}],
  "impression": {"person": "人名", "summary": "对TA的新印象", "score_delta": -0.2~0.2}
}]}
规则：
- memory.content 必须是脱离当次对话也能看懂的一句话记忆。
- 会话 rounds 达到或超过 max_session_rounds（当前为 5）时必须输出 status='completed' 并提供 summary 与 memory。
- 只有 status=completed 的会话才生成 memory/summary。
- relations 只写你确认存在且值得记的关系；不要为了关联而编造。
- elements 的 category 从 person/object/place/action/trait 中选择。
"""
    assert prompt == expected


def test_generation_prompt_exact_minimal():
    prompt = prompts.build_analysis_prompt(
        known_elements={},
        active_sessions=[],
        completed_summaries=[],
        messages=[{"seq": 1, "sender_name": "甲", "sender_id": "u1", "content": "你好"}],
        persona_text="",
        max_session_rounds=7,
    )
    expected = """你是记忆整理模块。阅读下面的新消息与已知上下文，整理话题会话并产出结构化记忆。
已知要素（已存在的实体，优先复用同一名称，不要重复创建）：
新消息（带索引）：
[1] 甲(u1): 你好

输出：仅输出一个 JSON 对象，不要任何解释文字。JSON 格式：
{"sessions": [{
  "session_id": "沿用已有 id 或新建 s1",
  "topic": "话题简述",
  "status": "ongoing|completed",
  "new_message_indices": [上面消息的索引数字],
  "rounds": 本会话累计轮次(数字),
  "keywords": ["关键词"],
  "emotion": "情绪",
  "summary": "已完成会话才需要：一段摘要",
  "memory": {"confidence": 0-1, "strength": "high/normal/max",
             "details": "背景", "emotion": "情绪",
             "participants": ["人名"], "location": "地点",
             "tags": ["标签"], "content": "值得长期记住的内容",
             "user_opinion": "用户观点", "assistant_opinion": "助手观点"},
  "elements": [{"name": "实体名", "category": "person|object|place|action|trait",
                "role": "与记忆的角色关系"}],
  "relations": [{"from": "实体A", "to": "实体B", "relation": "关系短语"}],
  "impression": {"person": "人名", "summary": "对TA的新印象", "score_delta": -0.2~0.2}
}]}
规则：
- memory.content 必须是脱离当次对话也能看懂的一句话记忆。
- 会话 rounds 达到或超过 max_session_rounds（当前为 7）时必须输出 status='completed' 并提供 summary 与 memory。
- 只有 status=completed 的会话才生成 memory/summary。
- relations 只写你确认存在且值得记的关系；不要为了关联而编造。
- elements 的 category 从 person/object/place/action/trait 中选择。
"""
    assert prompt == expected


def test_generation_prompt_preserves_multiline_and_backslashes():
    prompt = prompts.build_analysis_prompt(
        known_elements={},
        active_sessions=[],
        completed_summaries=[],
        messages=[
            {
                "seq": 1,
                "sender_name": "甲",
                "sender_id": "u1",
                "content": "路径 D:\\temp\n\n第二段",
            }
        ],
        persona_text="第一行\n\n含反斜杠 C:\\new 与 \\1\n末行",
        max_session_rounds=5,
    )
    expected = r"""你是记忆整理模块。阅读下面的新消息与已知上下文，整理话题会话并产出结构化记忆。
当前人格设定（用于语言风格和对“我”的行为理解）：第一行

含反斜杠 C:\new 与 \1
末行
已知要素（已存在的实体，优先复用同一名称，不要重复创建）：
新消息（带索引）：
[1] 甲(u1): 路径 D:\temp

第二段

输出：仅输出一个 JSON 对象，不要任何解释文字。JSON 格式：
{"sessions": [{
  "session_id": "沿用已有 id 或新建 s1",
  "topic": "话题简述",
  "status": "ongoing|completed",
  "new_message_indices": [上面消息的索引数字],
  "rounds": 本会话累计轮次(数字),
  "keywords": ["关键词"],
  "emotion": "情绪",
  "summary": "已完成会话才需要：一段摘要",
  "memory": {"confidence": 0-1, "strength": "high/normal/max",
             "details": "背景", "emotion": "情绪",
             "participants": ["人名"], "location": "地点",
             "tags": ["标签"], "content": "值得长期记住的内容",
             "user_opinion": "用户观点", "assistant_opinion": "助手观点"},
  "elements": [{"name": "实体名", "category": "person|object|place|action|trait",
                "role": "与记忆的角色关系"}],
  "relations": [{"from": "实体A", "to": "实体B", "relation": "关系短语"}],
  "impression": {"person": "人名", "summary": "对TA的新印象", "score_delta": -0.2~0.2}
}]}
规则：
- memory.content 必须是脱离当次对话也能看懂的一句话记忆。
- 会话 rounds 达到或超过 max_session_rounds（当前为 5）时必须输出 status='completed' 并提供 summary 与 memory。
- 只有 status=completed 的会话才生成 memory/summary。
- relations 只写你确认存在且值得记的关系；不要为了关联而编造。
- elements 的 category 从 person/object/place/action/trait 中选择。
"""
    assert prompt == expected


def test_generation_prompt_known_elements_dict_order():
    prompt = prompts.build_analysis_prompt(
        known_elements={"place": ["公园"], "person": ["张三"]},
        active_sessions=[],
        completed_summaries=[],
        messages=[{"seq": 1, "sender_name": "甲", "sender_id": "u1", "content": "你好"}],
        persona_text="",
        max_session_rounds=5,
    )
    lines = prompt.splitlines()
    place_idx = lines.index("- place: 公园")
    person_idx = lines.index("- person: 张三")
    assert place_idx < person_idx


# ---------------------------------------------------------------------------
# 注入文本快照
# ---------------------------------------------------------------------------

_IMPRESSION_TEXT = "【人物印象】\n小明: 话痨但靠谱 (好感度: 很高)"
_TOPICS = "周末计划"
_QUESTIONS = "周末去哪？"


def _recall_candidate():
    return scoring.RecallCandidate(
        memory=_mem("m1", "一起吃火锅", participants=["张三"])
    )


@pytest.mark.parametrize(
    ("has_impressions", "has_topics", "has_questions", "has_memories"),
    list(itertools.product([False, True], repeat=4)),
)
def test_injection_text_exact_all_block_combinations(
    has_impressions, has_topics, has_questions, has_memories
):
    impressions = _IMPRESSION_TEXT if has_impressions else ""
    topics = _TOPICS if has_topics else ""
    questions = _QUESTIONS if has_questions else ""
    memories = [_recall_candidate()] if has_memories else []
    date = time.strftime("%Y-%m-%d", time.localtime(NOW))

    blocks = []
    if has_impressions:
        blocks.append(_IMPRESSION_TEXT)
    if has_topics:
        blocks.append(f"【当前话题】{_TOPICS}")
    if has_questions:
        blocks.append(f"【待回应】{_QUESTIONS}")
    if has_memories:
        blocks.append(f"【相关记忆】\n1. ({date}) 我记得：一起吃火锅")
    expected = "\n\n".join(blocks)

    actual = prompts.build_injection_text(
        memories, impressions, topics, questions, "张三"
    )
    assert actual == expected
    if not (has_impressions or has_topics or has_questions or has_memories):
        assert actual == ""


def test_injection_text_sender_prefix():
    date = time.strftime("%Y-%m-%d", time.localtime(NOW))
    actual = prompts.build_injection_text(
        [_recall_candidate()], "", "", "", "李四"
    )
    assert actual == f"【相关记忆】\n1. ({date}) 一起吃火锅"


def test_injection_text_preserves_content_bytes():
    date = time.strftime("%Y-%m-%d", time.localtime(NOW))
    cand = scoring.RecallCandidate(
        memory=_mem(
            "m1",
            "路径 C:\\new\n\n第二段\\1",
            participants=["张三"],
        )
    )
    actual = prompts.build_injection_text([cand], "", "", "", "张三")
    expected = rf"""【相关记忆】
1. ({date}) 我记得：路径 C:\new

第二段\1"""
    assert actual == expected


# ---------------------------------------------------------------------------
# 召回排序与分数快照
# ---------------------------------------------------------------------------


def test_keyword_recall_order_and_scores(tmp_path):
    repo = _repo(tmp_path)
    try:
        repo.upsert_memory(_mem("m1", "火锅店吃大餐"))
        repo.upsert_memory(_mem("m2", "火锅店看电影"))
        svc = recall_mod.RecallService(
            repo,
            weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
            threshold=0.05,
        )
        fused = asyncio.run(svc.recall("g1", "火锅店 电影", NOW))
        assert [c.memory.id for c in fused] == ["m2", "m1"]
        assert math.isclose(fused[0].kw_score, 1.0)
        assert math.isclose(fused[1].kw_score, 0.5)
        for mid in ("m1", "m2"):
            mem = repo.get_memory(mid)
            assert mem is not None
            assert mem.last_accessed == NOW
            assert mem.access_count == 1
    finally:
        repo.close()


def test_graph_recall_order_and_scores(tmp_path):
    repo = _repo(tmp_path)
    try:
        person = repo.get_or_create_element("g1", "小明", "person", NOW)
        place = repo.get_or_create_element("g1", "公园", "place", NOW)
        repo.upsert_memory(_mem("m1", "小明去了公园"))
        repo.upsert_memory(_mem("m2", "周末去公园"))
        repo.link_memory_element("m1", person.id, "subject")
        repo.link_memory_element("m2", place.id, "subject")
        repo.upsert_connection(person.id, place.id, "常去", NOW)
        svc = recall_mod.RecallService(
            repo,
            weights={"kw": 0.0, "emb": 0.0, "graph": 1.0},
            threshold=0.05,
        )
        fused = asyncio.run(svc.recall("g1", "小明", NOW))
        assert [c.memory.id for c in fused] == ["m1", "m2"]
        assert math.isclose(fused[0].graph_score, 1.0)
        assert math.isclose(fused[1].graph_score, 0.5)
        for mid in ("m1", "m2"):
            mem = repo.get_memory(mid)
            assert mem is not None
            assert mem.last_accessed == NOW
            assert mem.access_count == 1
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# 仓储读取形状快照
# ---------------------------------------------------------------------------


def test_new_id_shape():
    a = repo_mod.new_id("elem")
    b = repo_mod.new_id("elem")
    assert a.startswith("elem_")
    assert len(a) == len("elem_") + 16
    int(a.split("_", 1)[1], 16)
    assert a != b


def test_element_read_shape(tmp_path):
    repo = _repo(tmp_path)
    try:
        elem = repo.get_or_create_element("g1", "张三", "person", NOW)
        assert elem.id.startswith("elem_")
        assert elem.scope_id == "g1"
        assert elem.name == "张三"
        assert elem.category == "person"
        assert elem.created_at == NOW
        assert elem.last_accessed == NOW
        assert elem.access_count == 0

        fetched = repo.get_element(elem.id)
        assert fetched == elem

        updated = repo.get_or_create_element("g1", "张三", "place", NOW + 1)
        assert updated.id == elem.id
        assert updated.category == "place"
        assert updated.created_at == NOW
        assert updated.last_accessed == NOW

        listed = repo.list_elements("g1")
        assert len(listed) == 1
        row = listed[0]
        assert row.id == elem.id
        assert row.scope_id == "g1"
        assert row.name == "张三"
        assert row.category == "place"
        assert row.created_at == NOW
        assert row.last_accessed == NOW
        assert row.access_count == 0
    finally:
        repo.close()


def test_session_read_shape(tmp_path):
    repo = _repo(tmp_path)
    try:
        session = models.Session(
            id="sess_fixed",
            scope_id="g1",
            topic="旅行",
            status="completed",
            rounds=3,
            summary="摘要",
            keywords=["旅行", "计划"],
            emotion="开心",
            created_at=NOW,
            updated_at=NOW + 5,
        )
        repo.upsert_session(session)

        got = repo.get_session("sess_fixed")
        assert got == session
        assert got.keywords == ["旅行", "计划"]
        assert got.emotion == "开心"

        listed = repo.list_sessions("g1")
        assert listed == [session]
        assert listed[0].keywords == ["旅行", "计划"]
        assert listed[0].emotion == "开心"

        filtered = repo.list_sessions("g1", status="completed", limit=1)
        assert filtered == [session]
        assert filtered[0].keywords == ["旅行", "计划"]
        assert filtered[0].emotion == "开心"
    finally:
        repo.close()


def test_impression_read_shape(tmp_path):
    repo = _repo(tmp_path)
    try:
        repo.upsert_impression("g1", "小明", 0.75, "靠谱", NOW + 2)

        imp = repo.get_impression("g1", "小明")
        assert imp == models.Impression(
            scope_id="g1",
            subject="小明",
            score=0.75,
            summary="靠谱",
            updated_at=NOW + 2,
        )
        assert imp.score == 0.75
        assert imp.summary == "靠谱"
        assert imp.updated_at == NOW + 2

        listed = repo.list_impressions("g1")
        assert len(listed) == 1
        assert listed[0] == imp
        assert listed[0].score == 0.75
        assert listed[0].summary == "靠谱"
        assert listed[0].updated_at == NOW + 2
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# 图谱数据快照
# ---------------------------------------------------------------------------


def test_prepare_graph_data_exact(tmp_path):
    repo = _repo(tmp_path)
    try:
        person = repo.get_or_create_element("g1", "小明", "person", NOW)
        place = repo.get_or_create_element("g1", "公园", "place", NOW)
        repo.upsert_memory(_mem("m1", "小明去了公园", strength=1.0))
        repo.link_memory_element("m1", person.id, "subject")
        repo.upsert_connection(person.id, place.id, "常去", NOW)

        from_id, to_id = repo_mod.MemoryRepository.canonical_edge(
            person.id, place.id
        )
        conns = repo.list_connections("g1")
        assert len(conns) == 1
        assert conns[0]["from_element"] == from_id
        assert conns[0]["to_element"] == to_id

        data = visualization.prepare_graph_data(repo, "g1")
        assert data == {
            "nodes": [
                {
                    "id": person.id,
                    "name": "小明",
                    "display_name": "小明(人物)",
                    "count": 1,
                    "avg_strength": 1.0,
                    "max_strength": 1.0,
                    "category": "person",
                },
                {
                    "id": place.id,
                    "name": "公园",
                    "display_name": "公园(场所)",
                    "count": 0,
                    "avg_strength": 0.0,
                    "max_strength": 0.0,
                    "category": "place",
                },
            ],
            "edges": [
                {
                    "id": f"{from_id}|{to_id}",
                    "from_element": from_id,
                    "to_element": to_id,
                    "strength": 1.0,
                    "relation": "常去",
                }
            ],
            "group_id": "g1",
            "error": None,
        }
    finally:
        repo.close()


def test_prepare_graph_data_empty_error(tmp_path):
    repo = _repo(tmp_path)
    try:
        assert visualization.prepare_graph_data(repo, "g1") == {
            "error": "记忆图谱为空, 无法生成图谱"
        }
    finally:
        repo.close()
