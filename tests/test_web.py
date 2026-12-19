"""
Web API 测试：Fake request/jsonify harness，覆盖搜索降级与各接口缺陷回归。
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(
    [
        "storage.repository",
        "domain.models",
        "domain.scoring",
        "domain.prompts",
        "application.visualization",
        "application.recall",
        "web.api",
    ]
)
api_mod = mods["memora.web.api"]
repo_mod = mods["memora.storage.repository"]
models = mods["memora.domain.models"]
visualization = mods["memora.application.visualization"]
recall_mod = mods["memora.application.recall"]


class FakeRequest:
    def __init__(self, args=None, json_body=None):
        self.args = dict(args or {})
        self._json = json_body or {}

    async def get_json(self):
        return self._json


def _jsonify(payload):
    return payload


def _unpack(result):
    """把 (payload, status) 或 payload 统一为 (payload, status)。"""
    if isinstance(result, tuple):
        return result[0], result[1]
    return result, 200


def _call_api(api, monkeypatch, method_name, *, args=None, body=None):
    monkeypatch.setattr(api_mod, "request", FakeRequest(args=args, json_body=body))
    monkeypatch.setattr(api_mod, "jsonify", _jsonify)
    return asyncio.run(getattr(api, method_name)())


def test_status_payload_without_switch_flag(tmp_path, monkeypatch):
    repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
    try:
        api = api_mod.MemoryWebAPI(repo, context=None)
        result = _call_api(api, monkeypatch, "api_status")
        assert result == {"db_path": repo.db_path, "web_enabled": True}
        assert "memory_enabled" not in result
    finally:
        repo.close()


class TestMemoriesSearch:
    def _call(self, api, args, monkeypatch):
        monkeypatch.setattr(api_mod, "request", FakeRequest(args))
        monkeypatch.setattr(api_mod, "jsonify", _jsonify)
        return asyncio.run(api.api_memories())

    def _repo_with_memories(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        repo.upsert_memory(models.Memory(
            id="m1", scope_id="g1", content="我们去了火锅店吃大餐",
            created_at=now, last_accessed=now,
        ))
        repo.upsert_memory(models.Memory(
            id="m2", scope_id="g1", content="learning Python daily",
            created_at=now, last_accessed=now,
        ))
        return repo

    def test_memories_search_long_terms_without_fts(self, tmp_path, monkeypatch):
        repo = self._repo_with_memories(tmp_path)
        try:
            repo.fts_enabled = False
            api = api_mod.MemoryWebAPI(repo, context=None)

            data = self._call(api, {"group_id": "g1", "q": "火锅店"}, monkeypatch)
            assert [m["id"] for m in data["memories"]] == ["m1"]

            data_ascii = self._call(api, {"group_id": "g1", "q": "Python"}, monkeypatch)
            assert [m["id"] for m in data_ascii["memories"]] == ["m2"]

            # 2 字短词仍走 LIKE 命中
            data_short = self._call(api, {"group_id": "g1", "q": "火锅"}, monkeypatch)
            assert [m["id"] for m in data_short["memories"]] == ["m1"]
        finally:
            repo.close()

    def test_memories_search_fts_enabled_keeps_existing_behavior(self, tmp_path, monkeypatch):
        repo = self._repo_with_memories(tmp_path)
        try:
            assert repo.fts_enabled is True
            api = api_mod.MemoryWebAPI(repo, context=None)

            data = self._call(api, {"group_id": "g1", "q": "火锅店"}, monkeypatch)
            assert [m["id"] for m in data["memories"]] == ["m1"]

            data_short = self._call(api, {"group_id": "g1", "q": "火锅"}, monkeypatch)
            assert [m["id"] for m in data_short["memories"]] == ["m1"]
        finally:
            repo.close()


class TestConnections:
    def test_delete_connection_with_graph_edge_id(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            person = repo.get_or_create_element("g1", "小明", "person", now)
            place = repo.get_or_create_element("g1", "公园", "place", now)
            mem = models.Memory(
                id="m1", scope_id="g1", content="小明去了公园",
                created_at=now, last_accessed=now,
            )
            repo.upsert_memory(mem)
            repo.link_memory_element(mem.id, person.id, "subject")
            repo.upsert_connection(person.id, place.id, "常去", now)

            graph = visualization.prepare_graph_data(repo, "g1")
            edge_id = graph["edges"][0].get("id")
            api = api_mod.MemoryWebAPI(repo, context=None)
            monkeypatch.setattr(api_mod, "request", FakeRequest(json_body={"id": edge_id}))
            monkeypatch.setattr(api_mod, "jsonify", _jsonify)
            result = asyncio.run(api.api_delete_connection())
            assert result == {"ok": True}
            assert repo.list_connections("g1") == []
        finally:
            repo.close()


def _repo_with_elements(tmp_path):
    repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
    now = time.time()
    person = repo.get_or_create_element("g1", "张三", "person", now)
    place = repo.get_or_create_element("g1", "公园", "place", now)
    other = repo.get_or_create_element("g2", "异地", "place", now)
    return repo, person, place, other


def _seed_memory(repo, linked):
    now = 500.0
    mem = models.Memory(
        id="m1",
        scope_id="g1",
        content="旧内容",
        details="旧细节",
        emotion="旧情绪",
        strength=0.5,
        created_at=now,
        last_accessed=now,
    )
    repo.upsert_memory(mem)
    if linked is not None:
        repo.link_memory_element("m1", linked.id, "")
    return mem


class TestCreateConnection:
    def _setup(self, tmp_path):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        person = repo.get_or_create_element("g1", "小明", "person", now)
        place = repo.get_or_create_element("g1", "小红", "place", now)
        return repo, person, place

    def test_connection_by_element_ids_keeps_existing_elements(self, tmp_path, monkeypatch):
        repo, person, place = self._setup(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_connection",
                body={
                    "group_id": "g1",
                    "from_element": person.id,
                    "to_element": place.id,
                },
            )
            payload, status = _unpack(res)
            assert status == 200
            assert payload["id"] == f"{person.id}|{place.id}"
            conns = repo.list_connections("g1")
            assert len(conns) == 1
            assert (conns[0]["from_element"], conns[0]["to_element"]) == (
                repo_mod.MemoryRepository.canonical_edge(person.id, place.id)
            )
            elems = repo.list_elements("g1")
            assert len(elems) == 2
            by_id = {e.id: e for e in elems}
            assert by_id[person.id].category == "person"
            assert by_id[place.id].category == "place"
        finally:
            repo.close()

    def test_connection_by_names_keeps_categories(self, tmp_path, monkeypatch):
        repo, person, place = self._setup(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_connection",
                body={"group_id": "g1", "from_element": "小明", "to_element": "小红"},
            )
            _payload, status = _unpack(res)
            assert status == 200
            conns = repo.list_connections("g1")
            assert len(conns) == 1
            assert (conns[0]["from_element"], conns[0]["to_element"]) == (
                repo_mod.MemoryRepository.canonical_edge(person.id, place.id)
            )
            elems = {e.name: e for e in repo.list_elements("g1")}
            assert set(elems) == {"小明", "小红"}
            assert elems["小明"].category == "person"
            assert elems["小红"].category == "place"
        finally:
            repo.close()

    def test_missing_elem_style_id_rejected_without_creating_elements(
        self, tmp_path, monkeypatch
    ):
        repo, person, _place = self._setup(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_connection",
                body={
                    "group_id": "g1",
                    "from_element": person.id,
                    "to_element": "elem_0123456789abcdef",
                },
            )
            payload, status = _unpack(res)
            assert status == 400
            assert payload == {"error": "to_element not found"}
            assert len(repo.list_elements("g1")) == 2
            assert repo.list_connections("g1") == []
        finally:
            repo.close()

    def test_from_element_must_exist(self, tmp_path, monkeypatch):
        repo, _person, place = self._setup(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_connection",
                body={"group_id": "g1", "from_element": "不存在", "to_element": place.id},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert payload == {"error": "from_element not found"}
            assert len(repo.list_elements("g1")) == 2
            assert repo.list_connections("g1") == []
        finally:
            repo.close()

    def test_new_plain_name_creates_trait_element(self, tmp_path, monkeypatch):
        repo, person, _place = self._setup(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_connection",
                body={"group_id": "g1", "from_element": person.id, "to_element": "新概念"},
            )
            _payload, status = _unpack(res)
            assert status == 200
            elems = {e.name: e for e in repo.list_elements("g1")}
            assert set(elems) == {"小明", "小红", "新概念"}
            assert elems["新概念"].category == "trait"
            conns = repo.list_connections("g1")
            assert len(conns) == 1
            assert (conns[0]["from_element"], conns[0]["to_element"]) == (
                repo_mod.MemoryRepository.canonical_edge(person.id, elems["新概念"].id)
            )
        finally:
            repo.close()


class TestUpdateConcept:
    def test_graph_node_name_saves_original_name(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            person = repo.get_or_create_element("g1", "张三", "person", now)
            mem = models.Memory(
                id="m1", scope_id="g1", content="张三来了",
                created_at=now, last_accessed=now,
            )
            repo.upsert_memory(mem)
            repo.link_memory_element(mem.id, person.id, "subject")
            graph = visualization.prepare_graph_data(repo, "g1")
            node = next(n for n in graph["nodes"] if n["id"] == person.id)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_concept",
                body={"id": person.id, "group_id": "g1", "name": node["name"]},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            assert repo.get_element(person.id).name == "张三"
        finally:
            repo.close()

    def test_update_concept_duplicate_name_conflict(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            xiaoming = repo.get_or_create_element("g1", "小明", "person", now)
            xiaohong = repo.get_or_create_element("g1", "小红", "place", now)
            repo.get_or_create_element("g2", "小刚", "person", now)
            api = api_mod.MemoryWebAPI(repo, context=None)

            res = _call_api(
                api, monkeypatch, "api_update_concept",
                body={"id": xiaoming.id, "group_id": "g1", "name": "小红"},
            )
            payload, status = _unpack(res)
            assert status == 409
            assert payload == {"error": "name exists"}
            assert repo.get_element(xiaoming.id).name == "小明"
            assert repo.get_element(xiaohong.id).name == "小红"

            # 另一 scope 有同名要素不影响本 scope 改名
            res = _call_api(
                api, monkeypatch, "api_update_concept",
                body={"id": xiaoming.id, "group_id": "g1", "name": "小刚"},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            assert repo.get_element(xiaoming.id).name == "小刚"

            res = _call_api(
                api, monkeypatch, "api_update_concept",
                body={"id": "elem_ffffffffffffffff", "group_id": "g1", "name": "某人"},
            )
            payload, status = _unpack(res)
            assert status == 404
        finally:
            repo.close()


class TestMemoryElementLinks:
    def test_create_memory_links_element_id(self, tmp_path, monkeypatch):
        repo, person, _place, _other = _repo_with_elements(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_memory",
                body={"group_id": "g1", "content": "张三去公园", "element_id": person.id},
            )
            payload, status = _unpack(res)
            assert status == 200
            links = repo.get_memory_elements(payload["id"])
            assert [(e.id, role) for e, role in links] == [(person.id, "")]
        finally:
            repo.close()

    def test_create_memory_rejects_foreign_element_id(self, tmp_path, monkeypatch):
        repo, _person, _place, other = _repo_with_elements(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_create_memory",
                body={"group_id": "g1", "content": "跨空间", "element_id": other.id},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert payload == {"error": "element_id not found"}
            assert repo.list_memories("g1") == []
        finally:
            repo.close()

    def test_update_element_id_only_replaces_link(self, tmp_path, monkeypatch):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "element_id": place.id},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            links = repo.get_memory_elements("m1")
            assert [e.id for e, _role in links] == [place.id]
            stored = repo.get_memory("m1")
            assert stored.content == "旧内容"
            assert stored.strength == 0.5
        finally:
            repo.close()

    def test_update_empty_element_id_clears_links(self, tmp_path, monkeypatch):
        repo, person, _place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "element_id": ""},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            assert repo.get_memory_elements("m1") == []
            stored = repo.get_memory("m1")
            assert stored.content == "旧内容"
        finally:
            repo.close()

    def test_update_scalar_and_element_id_together(self, tmp_path, monkeypatch):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={
                    "id": "m1",
                    "group_id": "g1",
                    "content": "新内容",
                    "details": "新细节",
                    "emotion": "开心",
                    "strength": 0.8,
                    "element_id": place.id,
                },
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            stored = repo.get_memory("m1")
            assert stored.content == "新内容"
            assert stored.details == "新细节"
            assert stored.emotion == "开心"
            assert stored.strength == 0.8
            links = repo.get_memory_elements("m1")
            assert [e.id for e, _role in links] == [place.id]
        finally:
            repo.close()

    def test_update_rejects_foreign_element_id_atomically(self, tmp_path, monkeypatch):
        repo, person, _place, other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={
                    "id": "m1",
                    "group_id": "g1",
                    "content": "不该写入",
                    "element_id": other.id,
                },
            )
            payload, status = _unpack(res)
            assert status == 400
            assert payload == {"error": "element_id not found"}
            stored = repo.get_memory("m1")
            assert stored.content == "旧内容"
            links = repo.get_memory_elements("m1")
            assert [e.id for e, _role in links] == [person.id]
        finally:
            repo.close()

    def test_update_invalid_strength_with_element_id_changes_nothing(
        self, tmp_path, monkeypatch
    ):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={
                    "id": "m1",
                    "group_id": "g1",
                    "content": "不该写入",
                    "strength": "abc",
                    "element_id": place.id,
                },
            )
            _payload, status = _unpack(res)
            assert status == 400
            stored = repo.get_memory("m1")
            assert stored.content == "旧内容"
            assert stored.strength == 0.5
            links = repo.get_memory_elements("m1")
            assert [e.id for e, _role in links] == [person.id]
        finally:
            repo.close()

    def test_update_matching_first_element_keeps_other_links(self, tmp_path, monkeypatch):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            repo.link_memory_element("m1", place.id, "")
            first_id = repo.get_memory_elements("m1")[0][0].id
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "element_id": first_id},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            links = repo.get_memory_elements("m1")
            assert {e.id for e, _role in links} == {person.id, place.id}
        finally:
            repo.close()

    def test_update_matching_linked_element_keeps_all_links(self, tmp_path, monkeypatch):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            repo.link_memory_element("m1", place.id, "")
            links_before = repo.get_memory_elements("m1")
            assert len(links_before) == 2
            existing_id = links_before[-1][0].id
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "element_id": existing_id},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            links_after = repo.get_memory_elements("m1")
            assert {e.id for e, _role in links_after} == {person.id, place.id}
        finally:
            repo.close()

    def test_update_unknown_memory_returns_404(self, tmp_path, monkeypatch):
        repo, _person, _place, _other = _repo_with_elements(tmp_path)
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "mem_missing", "group_id": "g1", "content": "x"},
            )
            _payload, status = _unpack(res)
            assert status == 404
        finally:
            repo.close()


class TestMemoryStrength:
    def test_create_memory_strength_validation_and_clamp(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            cases = [
                ({"group_id": "g1", "content": "零强度", "strength": 0}, 0.05),
                ({"group_id": "g1", "content": "越界", "strength": 99}, 1.0),
                ({"group_id": "g1", "content": "缺省"}, 1.0),
                ({"group_id": "g1", "content": "空串", "strength": ""}, 1.0),
            ]
            for body, expected_strength in cases:
                res = _call_api(api, monkeypatch, "api_create_memory", body=body)
                payload, status = _unpack(res)
                assert status == 200
                stored = repo.get_memory(payload["id"])
                assert stored.content == body["content"]
                assert abs(stored.strength - expected_strength) < 1e-9

            res = _call_api(
                api, monkeypatch, "api_create_memory",
                body={"group_id": "g1", "content": "非法强度", "strength": "abc"},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert all(m.content != "非法强度" for m in repo.list_memories("g1"))
        finally:
            repo.close()

    def test_update_memory_strength_clamped(self, tmp_path, monkeypatch):
        repo, person, _place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "strength": 99},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            assert repo.get_memory("m1").strength == 1.0
        finally:
            repo.close()

    def test_update_valid_strength_with_element_id_together(self, tmp_path, monkeypatch):
        repo, person, place, _other = _repo_with_elements(tmp_path)
        try:
            _seed_memory(repo, person)
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_update_memory",
                body={"id": "m1", "group_id": "g1", "strength": 0.3, "element_id": place.id},
            )
            payload, status = _unpack(res)
            assert status == 200 and payload == {"ok": True}
            stored = repo.get_memory("m1")
            assert stored.strength == 0.3
            links = repo.get_memory_elements("m1")
            assert [e.id for e, _role in links] == [place.id]
        finally:
            repo.close()


class TestAdjustImpression:
    def test_adjust_impression_requires_person(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        try:
            api = api_mod.MemoryWebAPI(repo, context=None)
            res = _call_api(
                api, monkeypatch, "api_adjust_impression",
                body={"group_id": "g1", "delta": 0.2},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert repo.get_impression("g1", "None") is None
            assert repo.list_impressions("g1") == []

            res = _call_api(
                api, monkeypatch, "api_adjust_impression",
                body={"group_id": "g1", "person": "", "delta": 0.2},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert repo.list_impressions("g1") == []

            res = _call_api(
                api, monkeypatch, "api_adjust_impression",
                body={"group_id": "g1", "person": "小明", "delta": "nan"},
            )
            payload, status = _unpack(res)
            assert status == 400
            assert repo.list_impressions("g1") == []

            res = _call_api(
                api, monkeypatch, "api_adjust_impression",
                body={"group_id": "g1", "person": "小明", "delta": 0.2},
            )
            payload, status = _unpack(res)
            assert status == 200
            assert abs(payload["score"] - 0.7) < 1e-9
            imp = repo.get_impression("g1", "小明")
            assert imp is not None and imp.subject == "小明"
        finally:
            repo.close()


class TestImpressions:
    def test_impressions_lists_impression_only_subjects(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            person = repo.get_or_create_element("g1", "张三", "person", now)
            repo.upsert_impression("g1", "张三", 0.8, "可靠", now)
            repo.upsert_impression("g1", "无要素的人", 0.7, "神秘", now)
            api = api_mod.MemoryWebAPI(repo, context=None)
            data = _call_api(
                api, monkeypatch, "api_impressions", args={"group_id": "g1"}
            )
            people = data["people"]
            assert len(people) == 2
            by_name = {p["name"]: p for p in people}
            assert by_name["张三"] == {"element_id": person.id, "name": "张三"}
            assert by_name["无要素的人"] == {"element_id": "", "name": "无要素的人"}
        finally:
            repo.close()


class TestMemoriesElementScope:
    def test_memories_element_id_is_scope_checked(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            elem_a = repo.get_or_create_element("scopeA", "甲", "person", now)
            mem = models.Memory(
                id="m1",
                scope_id="scopeA",
                content="scopeA 的记忆",
                created_at=now,
                last_accessed=now,
            )
            repo.upsert_memory(mem)
            repo.link_memory_element("m1", elem_a.id, "")
            api = api_mod.MemoryWebAPI(repo, context=None)

            res = _call_api(
                api, monkeypatch, "api_memories",
                args={"group_id": "scopeB", "element_id": elem_a.id},
            )
            payload, status = _unpack(res)
            assert status == 200
            assert payload["memories"] == []

            res = _call_api(
                api, monkeypatch, "api_memories",
                args={"group_id": "scopeA", "element_id": elem_a.id},
            )
            payload, status = _unpack(res)
            assert status == 200
            assert [m["id"] for m in payload["memories"]] == ["m1"]

            res = _call_api(
                api, monkeypatch, "api_memories",
                args={"group_id": "scopeA", "element_id": "elem_ffffffffffffffff"},
            )
            payload, status = _unpack(res)
            assert status == 200
            assert payload["memories"] == []
        finally:
            repo.close()


class TestMemoriesTouch:
    def test_get_memories_does_not_touch(self, tmp_path, monkeypatch):
        repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
        now = time.time()
        try:
            mem = models.Memory(
                id="m1",
                scope_id="g1",
                content="我们去了火锅店吃大餐",
                strength=1.0,
                created_at=111.0,
                last_accessed=111.0,
                access_count=0,
            )
            repo.upsert_memory(mem)
            elem = repo.get_or_create_element("g1", "火锅店", "place", now)
            repo.link_memory_element("m1", elem.id, "location")
            api = api_mod.MemoryWebAPI(repo, context=None)
            for args in (
                {"group_id": "g1"},
                {"group_id": "g1", "q": "火锅店"},
                {"group_id": "g1", "element_id": elem.id},
            ):
                data = _call_api(api, monkeypatch, "api_memories", args=args)
                assert [m["id"] for m in data["memories"]] == ["m1"]
                stored = repo.get_memory("m1")
                assert stored.last_accessed == 111.0
                assert stored.access_count == 0

            svc = recall_mod.RecallService(
                repo,
                weights={"kw": 1.0, "emb": 0.0, "graph": 0.0},
                threshold=0.1,
            )
            fused = asyncio.run(svc.recall("g1", "火锅店", now))
            assert [c.memory.id for c in fused] == ["m1"]
            stored = repo.get_memory("m1")
            assert stored.last_accessed == now
            assert stored.access_count == 1
        finally:
            repo.close()
