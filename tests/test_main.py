"""
Phase 4 薄集成测试：main.py 装配（stub context/config/event）。

覆盖：插件构造、scope 解析、on_message → ingest → formation flush 全链路、
on_llm_request 注入、terminate 清理。
"""

import asyncio
import inspect
import json
import logging
import re
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(["main"])
main_mod = mods["memora.main"]
MemoraConnectPlugin = main_mod.MemoraConnectPlugin
Memory = main_mod.Memory
Session = sys.modules["memora.domain.models"].Session


class FakeProvider:
    def __init__(self, reply: str = "ok"):
        self.reply = reply
        self.prompts = []
        self.call_count = 0
        self.last_prompt = None

    async def text_chat(self, prompt, contexts=None, **kw):
        self.call_count += 1
        self.prompts.append(prompt)
        self.last_prompt = prompt
        return types.SimpleNamespace(completion_text=self.reply)


class FakeMeta:
    def __init__(self, pid="", model=None, ptype=""):
        self.id = pid
        self.model = model
        self.type = ptype


class FakeChatProvider:
    def __init__(self, pid="chat-1", *, config=None, meta=None, reply="ok"):
        self.provider_config = {"id": pid}
        if config:
            self.provider_config.update(config)
        self._meta = meta
        self.reply = reply
        self.last_prompt = None
        self.text_chat_calls = 0

    def meta(self):
        return self._meta

    async def text_chat(self, prompt, contexts=None, **kw):
        self.text_chat_calls += 1
        self.last_prompt = prompt
        return types.SimpleNamespace(completion_text=self.reply)


class FakeEmbeddingProvider:
    def __init__(self, pid="emb-1", *, config=None, meta=None, vector=None, exc=None):
        self.provider_config = {"id": pid}
        if config:
            self.provider_config.update(config)
        self._meta = meta
        self.vector = [0.1, 0.2] if vector is None else vector
        self.exc = exc
        self.get_embedding_calls = []

    def meta(self):
        return self._meta

    async def get_embedding(self, text):
        self.get_embedding_calls.append(text)
        if self.exc is not None:
            raise self.exc
        return self.vector


class FakePersonaManager:
    def __init__(self, persona=None):
        self.persona = (
            persona
            if persona is not None
            else {"prompt": "傲娇猫娘", "name": "猫娘"}
        )
        self.calls = 0

    async def get_default_persona_v3(self):
        self.calls += 1
        return self.persona


class FakeContext:
    def __init__(self, reply: str = "ok"):
        self.provider = FakeProvider(reply)
        self.registered_routes = []
        self.providers_by_id = {}
        self.all_providers = []
        self.embedding_providers = []
        self.using_provider_calls = []
        self.persona_manager = FakePersonaManager()

    def register_web_api(self, path, handler, methods, desc):
        self.registered_routes.append(path)

    def get_provider_by_id(self, pid):
        return self.providers_by_id.get(pid)

    def get_all_providers(self):
        return list(self.all_providers)

    def get_all_embedding_providers(self):
        return list(self.embedding_providers)

    def get_using_provider(self, umo=None):
        self.using_provider_calls.append(umo)
        return self.provider


class AsyncFakeContext(FakeContext):
    def __init__(self, reply: str = "ok"):
        super().__init__(reply)
        self.async_provider = FakeProvider(reply)
        self.async_umo_calls = []

    async def get_using_provider_async(self, umo=None):
        self.async_umo_calls.append(umo)
        return self.async_provider


class FakeEvent:
    def __init__(self, text, group_id="g1", sender_id="u1", sender_name="张三",
                 private=False, at=True):
        self.message_str = text
        self._gid = group_id
        self._sid = sender_id
        self._name = sender_name
        self._private = private
        self._at = at

    def get_group_id(self):
        return self._gid

    def get_sender_id(self):
        return self._sid

    def get_sender_name(self):
        return self._name

    def is_private_chat(self):
        return self._private

    @property
    def is_at_or_wake_command(self):
        return self._at

    def plain_result(self, text):
        return ("plain", text)

    def image_result(self, path):
        return ("image", path)


class FakeReq:
    def __init__(self):
        self.extra_user_content_parts = []


def _build(tmp_path, reply="ok", context=None, **cfg_overrides):
    # StarTools.get_data_dir 指向临时目录
    star_mod = sys.modules["astrbot.api.star"]
    star_mod.StarTools.get_data_dir = staticmethod(lambda: tmp_path)
    cfg = {
        "enable_group_isolation": True,
        "topic_message_threshold": 2,
        "formation_idle_flush_seconds": 60,
        "llm_provider": "",
        "exclude_keywords": [],
    }
    cfg.update(cfg_overrides)
    context = context or FakeContext(reply)
    plugin = MemoraConnectPlugin(context, cfg)
    return plugin, context


async def _drain(plugin):
    for _ in range(50):
        pending = [t for t in plugin._background_tasks if not t.done()]
        if not pending:
            break
        await asyncio.gather(*pending)


async def _collect_plain(agen):
    out = []
    async for item in agen:
        if isinstance(item, tuple) and len(item) > 1:
            out.append(str(item[1]))
        else:
            out.append(str(item))
    return "\n".join(out)


class RecordingLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args, **kwargs):
        self.warnings.append(str(msg) % args if args else str(msg))

    def info(self, msg, *args, **kwargs):
        pass

    def error(self, msg, *args, **kwargs):
        pass


def _seed_legacy_scope(root: Path, kind: str) -> None:
    data_dir = root / "memora_connect"
    data_dir.mkdir(parents=True, exist_ok=True)
    repo = main_mod.MemoryRepository(str(data_dir / "memora.db"))
    try:
        now = time.time()
        if kind == "core":
            repo.upsert_memory(Memory(id="legacy_mem", scope_id="old_group",
                                      content="旧记忆", created_at=now,
                                      last_accessed=now))
            repo.get_or_create_element("old_group", "张三", "person", now)
            repo.upsert_impression("old_group", "张三", 0.6, "旧印象", now)
        elif kind == "sessions":
            repo.upsert_session(Session(id="legacy_s", scope_id="g_sess",
                                        topic="旧话题", created_at=now,
                                        updated_at=now))
        elif kind == "raw":
            repo.append_raw("g_raw", "旧缓冲", "u1", "甲", now)
        elif kind == "default":
            repo.upsert_memory(Memory(id="m_def", scope_id="default",
                                      content="默认空间", created_at=now,
                                      last_accessed=now))
    finally:
        repo.close()


def test_scope_resolution(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            assert plugin.resolve_scope(FakeEvent("x", group_id="123")) == "123"
            assert plugin.resolve_scope(FakeEvent("x", group_id="", sender_id="u9",
                                                  private=True)) == "u:u9"
            plugin.cfg["enable_group_isolation"] = False
            assert plugin.resolve_scope(FakeEvent("x", group_id="123")) == "default"
            assert plugin.resolve_scope(FakeEvent("x", group_id="", sender_id="u9",
                                                  private=True)) == "default"
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_warn_legacy_non_default_scopes_when_isolation_disabled(tmp_path, monkeypatch):
    async def run():
        for kind in ("core", "sessions", "raw"):
            rec = RecordingLogger()
            root = tmp_path / kind
            _seed_legacy_scope(root, kind)
            monkeypatch.setattr(main_mod, "logger", rec)
            plugin, _ = _build(root, enable_group_isolation=False)
            try:
                assert any(
                    "非 default scope" in w
                    and "旧版群聊历史" in w
                    and "不会自动合并" in w
                    and "恢复 enable_group_isolation" in w
                    for w in rec.warnings
                ), (kind, rec.warnings)
            finally:
                await plugin.terminate()

        # 开启隔离时不告警
        rec = RecordingLogger()
        root = tmp_path / "isolated"
        _seed_legacy_scope(root, "core")
        monkeypatch.setattr(main_mod, "logger", rec)
        plugin, _ = _build(root, enable_group_isolation=True)
        try:
            assert not any("非 default scope" in w for w in rec.warnings)
        finally:
            await plugin.terminate()

        # 仅有 default scope 时不告警
        rec = RecordingLogger()
        root = tmp_path / "only_default"
        _seed_legacy_scope(root, "default")
        monkeypatch.setattr(main_mod, "logger", rec)
        plugin, _ = _build(root, enable_group_isolation=False)
        try:
            assert not any("非 default scope" in w for w in rec.warnings)
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_group_message_gate_at_only(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            await plugin.on_message(FakeEvent("群聊闲聊", at=False))
            assert plugin.repo.count_raw("g1") == 0
            await plugin.on_message(FakeEvent("群聊@了", at=True))
            assert plugin.repo.count_raw("g1") == 1
            await plugin.on_message(FakeEvent("私聊消息", group_id="", private=True,
                                              at=False))
            assert plugin.repo.count_raw("u:u1") == 1
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_group_message_gate_all_mode(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path, group_chat_memory_mode="all")
        try:
            await plugin.on_message(FakeEvent("群聊闲聊", at=False))
            assert plugin.repo.count_raw("g1") == 1
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_message_to_memory_pipeline(tmp_path):
    reply = json.dumps(
        {
            "sessions": [
                {
                    "session_id": "",
                    "topic": "测试话题",
                    "status": "completed",
                    "rounds": 1,
                    "memory": {"content": "用户喜欢在群里聊火锅", "confidence": 0.9,
                               "strength": "normal"},
                    "elements": [{"name": "火锅", "category": "object", "role": "object"}],
                    "relations": [],
                    "impression": {"person": "张三", "summary": "爱吃火锅", "score_delta": 0.1},
                }
            ]
        },
        ensure_ascii=False,
    )

    async def run():
        plugin, context = _build(tmp_path, reply=reply)
        try:
            ev1 = FakeEvent("今晚吃火锅去吗", group_id="g1")
            ev2 = FakeEvent("走走走 嗨吃", group_id="g1")
            await plugin.on_message(ev1)
            # 阈值=2：第二条消息触发 flush
            await plugin.on_message(ev2)
            await _drain(plugin)

            mems = plugin.repo.list_memories("g1")
            assert len(mems) == 1
            assert mems[0].content == "用户喜欢在群里聊火锅"
            assert plugin.repo.get_impression("g1", "张三") is not None
            assert context.provider.last_prompt and "新消息" in context.provider.last_prompt
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_message_filters(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path, exclude_keywords=["广告"])
        try:
            # 指令前缀跳过
            await plugin.on_message(FakeEvent("/help"))
            await plugin.on_message(FakeEvent("!hi"))
            await plugin.on_message(FakeEvent("！签到"))
            assert plugin.repo.count_raw("g1") == 0
            # 排除关键词跳过
            await plugin.on_message(FakeEvent("这是广告内容"))
            assert plugin.repo.count_raw("g1") == 0
            # 正常入站
            await plugin.on_message(FakeEvent("正常聊天"))
            assert plugin.repo.count_raw("g1") == 1
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_llm_request_injection(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            mem_id = await plugin.add_memory_api("张三和老王是同学", group_id="g1")
            elem = plugin.repo.get_or_create_element("g1", "老王", "person", time.time())
            plugin.repo.link_memory_element(mem_id, elem.id, "subject")
            plugin.repo.upsert_impression("g1", "老王", 0.7, "靠谱", time.time())

            req = FakeReq()
            # 群聊需 @bot 才进入记忆管线
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            texts = [getattr(p, "text", "") for p in req.extra_user_content_parts]
            assert any("【相关记忆】" in t for t in texts)
            assert any("老王" in t and "靠谱" in t for t in texts)
            # 注入块只标记为临时，不往 TextPart 上附加属性（真实宿主里它是 pydantic 模型）
            assert set(vars(req.extra_user_content_parts[0])) == {"type", "text"}

            # 不重复注入
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            assert len(req.extra_user_content_parts) == 1
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_stub_text_part_rejects_unknown_attributes():
    """测试桩必须与真实 TextPart 一致：未声明的属性写入会抛 ValueError。"""
    part = main_mod.TextPart(text="x").mark_as_temp()
    with pytest.raises(ValueError):
        part._memora_injected = True


def test_llm_request_dedup_without_memory_marker(tmp_path):
    """自定义注入模板删掉 {memories} 甚至不含任何占位符时，同一请求也不重复注入。"""
    async def run():
        # 只有印象块：注入文本里没有【相关记忆】，靠【人物印象】标题去重
        plugin, _ = _build(tmp_path, memory_injection_prompt="参考印象：\n{impressions}")
        try:
            plugin.repo.upsert_impression("g1", "老王", 0.7, "靠谱", time.time())
            req = FakeReq()
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            first = getattr(req.extra_user_content_parts[0], "text", "")
            assert "靠谱" in first and "【相关记忆】" not in first
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            assert len(req.extra_user_content_parts) == 1
        finally:
            await plugin.terminate()

        # 纯文字模板（没有占位符也没有块标题）：靠全文相同去重
        plugin, _ = _build(tmp_path, memory_injection_prompt="请自然地参考已有记忆")
        try:
            req = FakeReq()
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            assert len(req.extra_user_content_parts) == 1
            await plugin.on_llm_request(FakeEvent("老王是谁", group_id="g1", at=True), req)
            assert len(req.extra_user_content_parts) == 1
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_private_scope_isolated(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            await plugin.add_memory_api("私房话", group_id="u:u5")
            assert plugin.repo.stats("u:u5")["memories"] == 1
            assert plugin.repo.stats("g1")["memories"] == 0
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_terminate_closes_repo(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        sweeper = plugin._sweeper_task
        await plugin.terminate()
        assert sweeper.cancelled() or sweeper.done()
        try:
            plugin.repo.count_raw("g1")
            raise AssertionError("repo 应已关闭")
        except RuntimeError:
            pass

    asyncio.run(run())


def test_memory_graph_yields_image_result(tmp_path, monkeypatch):
    image_path = str(tmp_path / "graph.png")

    async def fake_generate_graph_image(repo, scope_id, out_dir, layout_style):
        return image_path

    async def run():
        plugin, _ = _build(tmp_path)
        try:
            monkeypatch.setattr(
                main_mod, "generate_graph_image", fake_generate_graph_image
            )
            results = []
            async for item in plugin.memory_graph(
                FakeEvent("图谱", group_id="g1")
            ):
                results.append(item)
            assert ("image", image_path) in results
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_conf_schema_provider_selectors():
    schema_path = Path(__file__).resolve().parent.parent / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert "enable_memory_system" not in schema
    assert "open_topic_retention_days" not in schema
    assert "enable_group_isolation" in schema
    llm = schema["llm_provider"]
    emb = schema["embedding_provider"]
    assert llm["type"] == "string"
    assert llm["default"] == ""
    assert llm["_special"] == "select_provider"
    assert emb["type"] == "string"
    assert emb["default"] == ""
    assert emb["_special"] == "select_provider_embedding"
    for hint in (llm["hint"], emb["hint"]):
        assert "留空" in hint
        assert "可读取字段" in hint
        assert "匹配不到" in hint
    assert "回退默认对话模型" in llm["hint"]
    assert "跳过语义召回" in emb["hint"]
    recall = schema["enable_embedding_recall"]
    assert "第一个已启用的嵌入提供商" in recall["hint"]
    assert "未配置时自动跳过" not in recall["hint"]


def test_resolve_chat_provider_explicit_id_and_legacy(tmp_path):
    async def run():
        plugin, context = _build(tmp_path)
        try:
            explicit = FakeChatProvider("chat-explicit", reply="explicit")
            context.providers_by_id["chat-explicit"] = explicit
            plugin.cfg["llm_provider"] = "chat-explicit"
            assert await plugin.adapter.resolve_chat_provider() is explicit
            assert await plugin.adapter.ask_llm("hi") == "explicit"
            assert explicit.last_prompt == "hi"

            # 命中但类型不是对话提供商：拒绝并回退默认对话模型
            context.providers_by_id["emb-id"] = FakeEmbeddingProvider("emb-id")
            plugin.cfg["llm_provider"] = "emb-id"
            assert await plugin.adapter.resolve_chat_provider() is context.provider

            # 旧值按 provider_config 实例 ID 匹配
            by_config_id = FakeChatProvider("real-id")
            context.providers_by_id.clear()
            context.all_providers = [by_config_id]
            plugin.cfg["llm_provider"] = "real-id"
            assert await plugin.adapter.resolve_chat_provider() is by_config_id

            # 旧值按源 ID、适配器 type 等别名匹配
            by_source = FakeChatProvider(
                "inst-a",
                config={
                    "provider_source_id": "legacy-source",
                    "type": "openai_chat_completion",
                },
            )
            context.all_providers = [by_source]
            for raw in ("legacy-source", "openai_chat_completion"):
                plugin.cfg["llm_provider"] = raw
                assert await plugin.adapter.resolve_chat_provider() is by_source

            # 旧值按 provider / meta 字段匹配
            by_meta = FakeChatProvider(
                "inst-b",
                config={"provider": "custom-provider"},
                meta=FakeMeta(pid="inst-b", model="meta-model", ptype="some_type"),
            )
            context.all_providers = [by_meta]
            for raw in ("custom-provider", "meta-model", "some_type"):
                plugin.cfg["llm_provider"] = raw
                assert await plugin.adapter.resolve_chat_provider() is by_meta

            # 旧默认值 "openai" 宽松匹配 openai 系适配器
            old_default = FakeChatProvider(
                "acct-openai",
                config={"type": "openai_chat_completion"},
                meta=FakeMeta(pid="acct-openai", model="gpt-4o",
                              ptype="openai_chat_completion"),
            )
            context.all_providers = [old_default]
            plugin.cfg["llm_provider"] = "openai"
            assert await plugin.adapter.resolve_chat_provider() is old_default

            # 旧值按可读取的显示名匹配
            named = FakeChatProvider("inst-c", config={"name": "我的对话模型"})
            named.name = "显示名"
            context.all_providers = [named]
            for raw in ("我的对话模型", "显示名"):
                plugin.cfg["llm_provider"] = raw
                assert await plugin.adapter.resolve_chat_provider() is named
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_resolve_embedding_provider_explicit_legacy_empty_and_type(tmp_path):
    async def run():
        plugin, context = _build(tmp_path)
        try:
            emb = FakeEmbeddingProvider("emb-1")
            context.providers_by_id["emb-1"] = emb
            plugin.cfg["embedding_provider"] = "emb-1"
            assert plugin.adapter.resolve_embedding_provider() is emb

            legacy = FakeEmbeddingProvider(
                "emb-legacy",
                config={
                    "provider_source_id": "embed-source",
                    "type": "openai_embedding",
                },
            )
            context.embedding_providers = [legacy]
            for raw in ("embed-source", "openai_embedding"):
                plugin.cfg["embedding_provider"] = raw
                assert plugin.adapter.resolve_embedding_provider() is legacy

            # AstrBot 嵌入适配器把模型名放在 provider_config["embedding_model"]，
            # meta().model 为空，旧配置按模型名也要能匹配
            by_config_model = FakeEmbeddingProvider(
                "emb-config-model",
                config={"embedding_model": "text-embedding-3-small"},
                meta=FakeMeta(pid="emb-config-model", model="", ptype="openai_embedding"),
            )
            context.embedding_providers = [by_config_model]
            plugin.cfg["embedding_provider"] = "text-embedding-3-small"
            assert plugin.adapter.resolve_embedding_provider() is by_config_model

            by_instance_model = FakeEmbeddingProvider(
                "emb-instance-model",
                meta=FakeMeta(pid="emb-instance-model", model="", ptype="gemini_embedding"),
            )
            by_instance_model.model = "gemini-embedding-001"
            context.embedding_providers = [by_instance_model]
            plugin.cfg["embedding_provider"] = "gemini-embedding-001"
            assert plugin.adapter.resolve_embedding_provider() is by_instance_model

            first = FakeEmbeddingProvider("first")
            second = FakeEmbeddingProvider("second")
            context.embedding_providers = [first, second]
            plugin.cfg["embedding_provider"] = ""
            assert plugin.adapter.resolve_embedding_provider() is first

            context.embedding_providers = []
            assert plugin.adapter.resolve_embedding_provider() is None

            # 误选对话提供商：拒绝且不调用 text_chat，也不回退到其它嵌入提供商
            chat = FakeChatProvider("chat-1")
            context.providers_by_id["chat-1"] = chat
            context.embedding_providers = [first]
            plugin.cfg["embedding_provider"] = "chat-1"
            assert plugin.adapter.resolve_embedding_provider() is None
            assert await plugin.adapter.get_embedding("你好") == []
            assert chat.text_chat_calls == 0
            assert first.get_embedding_calls == []
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_resolve_chat_provider_empty_async_and_umo(tmp_path):
    async def run():
        async_context = AsyncFakeContext()
        plugin, _ = _build(tmp_path / "a", context=async_context)
        try:
            plugin.cfg["llm_provider"] = ""
            assert (
                await plugin.adapter.resolve_chat_provider(umo="g1:u2")
                is async_context.async_provider
            )
            assert async_context.async_umo_calls == ["g1:u2"]
            assert async_context.using_provider_calls == []
        finally:
            await plugin.terminate()

        # 老宿主没有 get_using_provider_async，同步回退并透传 umo
        sync_context = FakeContext()
        plugin, _ = _build(tmp_path / "b", context=sync_context)
        try:
            plugin.cfg["llm_provider"] = ""
            assert await plugin.adapter.resolve_chat_provider("group:u1") is sync_context.provider
            assert sync_context.using_provider_calls == ["group:u1"]
            plugin.cfg["llm_provider"] = "missing-provider"
            assert await plugin.adapter.resolve_chat_provider(umo="g2:u3") is sync_context.provider
            assert sync_context.using_provider_calls[-1] == "g2:u3"
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_get_embedding_only_calls_get_embedding_and_validates(tmp_path):
    async def run():
        plugin, context = _build(tmp_path)
        try:
            calls = {"embeddings": 0, "get_embedding": 0}

            class AliasProvider:
                def __init__(self):
                    self.provider_config = {"id": "alias-provider"}

                async def embeddings(self, text):
                    calls["embeddings"] += 1
                    return [9.9]

                async def get_embedding(self, text):
                    calls["get_embedding"] += 1
                    return [0.1, 0.2]

            context.providers_by_id["alias-provider"] = AliasProvider()
            plugin.cfg["embedding_provider"] = "alias-provider"
            assert await plugin.adapter.get_embedding("文本") == [0.1, 0.2]
            assert calls == {"embeddings": 0, "get_embedding": 1}

            batch_calls = 0

            class BatchOnlyProvider:
                def __init__(self):
                    self.provider_config = {"id": "batch-provider"}

                async def get_embeddings(self, texts):
                    nonlocal batch_calls
                    batch_calls += 1
                    return [[0.1, 0.2]]

            context.providers_by_id["batch-provider"] = BatchOnlyProvider()
            plugin.cfg["embedding_provider"] = "batch-provider"
            assert await plugin.adapter.get_embedding("文本") == []
            assert batch_calls == 0

            class NestedProvider:
                def __init__(self):
                    self.provider_config = {"id": "nested-provider"}

                async def get_embedding(self, text):
                    return [[0.1, 0.2]]

            context.providers_by_id["nested-provider"] = NestedProvider()
            plugin.cfg["embedding_provider"] = "nested-provider"
            assert await plugin.adapter.get_embedding("文本") == []

            class BoolProvider:
                def __init__(self):
                    self.provider_config = {"id": "bool-provider"}

                async def get_embedding(self, text):
                    return [True, 0.2]

            context.providers_by_id["bool-provider"] = BoolProvider()
            plugin.cfg["embedding_provider"] = "bool-provider"
            assert await plugin.adapter.get_embedding("文本") == []

            class IntProvider:
                def __init__(self):
                    self.provider_config = {"id": "int-provider"}

                async def get_embedding(self, text):
                    return [1, 2]

            context.providers_by_id["int-provider"] = IntProvider()
            plugin.cfg["embedding_provider"] = "int-provider"
            assert await plugin.adapter.get_embedding("文本") == [1.0, 2.0]

            class ErrorProvider:
                def __init__(self):
                    self.provider_config = {"id": "error-provider"}

                async def get_embedding(self, text):
                    raise RuntimeError("boom")

            context.providers_by_id["error-provider"] = ErrorProvider()
            plugin.cfg["embedding_provider"] = "error-provider"
            assert await plugin.adapter.get_embedding("文本") == []
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_invalid_provider_fallbacks(tmp_path):
    async def run():
        plugin, context = _build(tmp_path)
        try:
            context.provider = None
            emb_only = FakeEmbeddingProvider("emb-only")
            context.providers_by_id["emb-only"] = emb_only
            plugin.cfg["llm_provider"] = "missing-llm"
            plugin.cfg["embedding_provider"] = "missing-embedding"
            assert await plugin.adapter.resolve_chat_provider() is None
            with pytest.raises(RuntimeError):
                await plugin.adapter.ask_llm("hi")

            chat = FakeChatProvider("chat-only")
            context.providers_by_id["chat-only"] = chat
            context.all_providers = [chat]
            plugin.cfg["llm_provider"] = "emb-only"
            assert await plugin.adapter.resolve_chat_provider() is None

            context.embedding_providers = []
            assert plugin.adapter.resolve_embedding_provider() is None
            assert await plugin.adapter.get_embedding("hi") == []
            assert chat.text_chat_calls == 0
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_adapter_minimal_config_uses_get_defaults(tmp_path):
    async def run():
        star_mod = sys.modules["astrbot.api.star"]
        star_mod.StarTools.get_data_dir = staticmethod(lambda: tmp_path)
        context = FakeContext()
        plugin = MemoraConnectPlugin(context, {})
        try:
            plugin.cfg["llm_provider"] = "missing-provider"
            assert await plugin.adapter.resolve_chat_provider() is context.provider
            assert await plugin.adapter.get_embedding("文本") == []
            assert await plugin.adapter.persona_text() == "傲娇猫娘"
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_persona_text_awaits_and_reads_prompt(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        plugin, context = _build(tmp_path, reply=reply, topic_message_threshold=1)
        try:
            assert await plugin.adapter.persona_text() == "傲娇猫娘"
            assert context.persona_manager.calls == 1
            plugin.cfg["enable_persona_injection_in_memory_generation"] = False
            assert await plugin.adapter.persona_text() == ""
            plugin.cfg["enable_persona_injection_in_memory_generation"] = True

            await plugin.on_message(FakeEvent("聊聊火锅", group_id="g1"))
            await _drain(plugin)
            assert context.provider.last_prompt
            assert "傲娇猫娘" in context.provider.last_prompt
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_recall_displays_full_id_and_delete_succeeds(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            mid = await plugin.add_memory_api("一条可以删除的记忆", group_id="g1")
            text = await _collect_plain(
                plugin.memory_recall(FakeEvent("回忆", group_id="g1"))
            )
            match = re.search(r"\[ID:([^\]]+)\]", text)
            assert match is not None
            assert match.group(1) == mid
            deleted = await _collect_plain(
                plugin.memory_delete(FakeEvent("删除", group_id="g1"), match.group(1))
            )
            assert "记忆已删除" in deleted
            assert plugin.repo.get_memory(mid) is None
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_tools_and_commands_available_with_legacy_switch_false(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path, enable_memory_system=False)
        try:
            ev = FakeEvent("测试消息", group_id="g1")
            created = await plugin.create_memory_tool(ev, "旧配置残留关闭时写入")
            assert "记忆创建成功" in created
            recorded = await plugin.record_impression_tool(ev, "李四", "外向", "0.8")
            assert "记录印象成功" in recorded
            recalled = await plugin.recall_memory_tool(ev, "旧配置")
            assert "记忆召回结果" in recalled
            status = await _collect_plain(plugin.memory_status(ev))
            assert "记忆系统状态" in status
            assert "已禁用" not in status
            assert len(plugin.repo.list_memories("g1")) == 1
            assert plugin.repo.get_impression("g1", "李四") is not None
            assert await plugin.create_memory_tool(ev, "") == "创建记忆失败：内容为空"
            assert await plugin.recall_memory_tool(ev, "") == "没有相关记忆"
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_record_impression_api_keeps_details_and_person(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            ok = await plugin.record_impression_api(
                "李四", "内向", 0.7, details="喜欢安静地看书", group_id="g1"
            )
            assert ok is True
            imp = plugin.repo.get_impression("g1", "李四")
            assert imp.summary == "内向（喜欢安静地看书）"
            assert abs(imp.score - 0.7) < 1e-9
            elems = plugin.repo.list_elements("g1")
            assert any(e.name == "李四" and e.category == "person" for e in elems)

            assert await plugin.record_impression_api(None, "x", 0.5) is False
            assert await plugin.record_impression_api("张三", None, 0.5) is False
            assert await plugin.record_impression_api("   ", "x", 0.5) is False
            assert await plugin.record_impression_api("张三", "   ", 0.5) is False

            ok = await plugin.record_impression_api(
                "李四", "内向", None, details=None, group_id="g1"
            )
            assert ok is True
            imp2 = plugin.repo.get_impression("g1", "李四")
            assert abs(imp2.score - 0.7) < 1e-9
            assert imp2.summary == "内向"
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_record_impression_tool_details_score_and_person(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            ev = FakeEvent("测试", group_id="g1")
            res = await plugin.record_impression_tool(
                ev, "李四", "外向", details="喜欢热闹"
            )
            assert res == "记录印象成功，李四 的好感度为 0.50"
            imp = plugin.repo.get_impression("g1", "李四")
            assert imp.summary == "外向（喜欢热闹）"
            assert abs(imp.score - 0.5) < 1e-9
            elems = plugin.repo.list_elements("g1")
            assert any(e.name == "李四" and e.category == "person" for e in elems)

            res = await plugin.record_impression_tool(ev, "李四", "很外向", "0.8")
            assert res == "记录印象成功，李四 的好感度为 0.80"
            for empty_score in (None, "", "abc"):
                res = await plugin.record_impression_tool(
                    ev, "李四", "稳定外向", empty_score, "新细节"
                )
                assert res == "记录印象成功，李四 的好感度为 0.80"
                imp = plugin.repo.get_impression("g1", "李四")
                assert imp.summary == "稳定外向（新细节）"
                assert abs(imp.score - 0.8) < 1e-9

            res = await plugin.record_impression_tool(ev, "李四", "上限", "2")
            assert res == "记录印象成功，李四 的好感度为 1.00"
            assert (
                await plugin.record_impression_tool(ev, "  ", "x")
                == "记录印象失败：参数不完整"
            )
            assert (
                await plugin.record_impression_tool(ev, "张三", " ")
                == "记录印象失败：参数不完整"
            )
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_adjust_impression_tool_preserves_summary(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            ev = FakeEvent("测试", group_id="g1")
            now = time.time()
            plugin.repo.upsert_impression("g1", "张三", 0.6, "爱吃火锅，性格爽朗", now)
            res = await plugin.adjust_impression_tool(ev, "张三", "0.1", "帮了忙")
            assert "调整印象成功" in res
            imp = plugin.repo.get_impression("g1", "张三")
            assert abs(imp.score - 0.7) < 1e-9
            assert "爱吃火锅，性格爽朗" in imp.summary
            assert "帮了忙" in imp.summary

            for reason in (None, "", "   "):
                res = await plugin.adjust_impression_tool(ev, "张三", "0.0", reason)
                assert "调整印象成功" in res
                assert plugin.repo.get_impression("g1", "张三").summary == imp.summary

            res = await plugin.adjust_impression_tool(ev, "王五", "0.1", "初次见面")
            assert "调整印象成功" in res
            imp_empty = plugin.repo.get_impression("g1", "王五")
            assert imp_empty is not None
            assert "初次见面" in imp_empty.summary

            res = await plugin.adjust_impression_tool(ev, None, "0.1", "x")
            assert "参数不完整" in res
            res = await plugin.adjust_impression_tool(ev, "   ", "0.1", "x")
            assert "参数不完整" in res
            assert plugin.repo.get_impression("g1", "") is None
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_restart_recovers_pending_raw(tmp_path):
    reply = json.dumps(
        {
            "sessions": [
                {
                    "topic": "旧缓冲话题",
                    "status": "completed",
                    "rounds": 1,
                    "memory": {
                        "content": "重启前的缓冲被整理成记忆",
                        "confidence": 0.9,
                        "strength": "normal",
                    },
                    "elements": [],
                    "relations": [],
                }
            ]
        },
        ensure_ascii=False,
    )

    async def run():
        plugin1, _ = _build(tmp_path, reply=reply, topic_message_threshold=5)
        try:
            await plugin1.on_message(FakeEvent("重启前的消息", group_id="g1"))
            assert plugin1.repo.count_raw("g1") == 1
        finally:
            await plugin1.terminate()

        now = time.time()
        plugin2, _ = _build(tmp_path, reply=reply, topic_message_threshold=5)
        try:
            due = plugin2.ingest.scopes_due_flush(now + 60)
            assert "g1" in due
            for scope in due:
                plugin2._spawn(plugin2._flush(scope))
            await _drain(plugin2)
            mems = plugin2.repo.list_memories("g1")
            assert len(mems) == 1
            assert mems[0].content == "重启前的缓冲被整理成记忆"
            assert plugin2.repo.count_raw("g1") == 0
        finally:
            await plugin2.terminate()

    asyncio.run(run())


def test_add_memory_api_sets_participants(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            mid = await plugin.add_memory_api(
                "一起吃饭",
                group_id="g1",
                participants="张三，李四,张三",
                elements=json.dumps(
                    [
                        {"name": "王五", "category": "person"},
                        {"name": "火锅店", "category": "place"},
                    ],
                    ensure_ascii=False,
                ),
            )
            mem = plugin.repo.get_memory(mid)
            assert mem is not None
            assert len(mem.participants) == len(set(mem.participants))
            assert set(mem.participants) == {"张三", "李四", "王五"}
            elems = {e.name: e.category for e in plugin.repo.list_elements("g1")}
            assert elems.get("王五") == "person"
            assert elems.get("火锅店") == "place"
            links = plugin.repo.get_memory_elements(mid)
            assert {e.name for e, _ in links} == {"王五", "火锅店"}

            mid2 = await plugin.add_memory_api(
                "内容",
                group_id="g1",
                theme=None,
                details=None,
                participants=None,
                location=None,
                emotion=None,
                tags=None,
                elements=None,
            )
            assert mid2
            mem2 = plugin.repo.get_memory(mid2)
            assert mem2 is not None
            assert mem2.participants == []

            mid3 = await plugin.add_memory_api(
                "混合",
                group_id="g1",
                participants=None,
                elements=json.dumps(
                    [
                        {"name": "赵六", "category": "person"},
                        {"name": "咖啡馆", "category": "place"},
                    ],
                    ensure_ascii=False,
                ),
            )
            mem3 = plugin.repo.get_memory(mid3)
            assert mem3 is not None
            assert set(mem3.participants) == {"赵六"}
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_create_memory_tool_has_no_unused_allow_forget(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path)
        try:
            sig = inspect.signature(plugin.create_memory_tool)
            assert "allow_forget" not in sig.parameters
            assert "allow_forget" not in (plugin.create_memory_tool.__doc__ or "")
            res = await plugin.create_memory_tool(
                FakeEvent("工具调用", group_id="g1"),
                content="用户喜欢猫",
                theme="爱好",
                elements="",
                details="",
                emotion="开心",
                confidence="0.8",
                participants="",
                location="",
                tags="",
            )
            assert "记忆创建成功" in res
            assert plugin.repo.list_memories("g1")
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_backlog_flushes_automatically_across_batches(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        plugin, context = _build(
            tmp_path,
            reply=reply,
            topic_message_threshold=5,
            conversation_history_count=2,
        )
        try:
            for i in range(1, 6):
                await plugin.on_message(FakeEvent(f"消息{i}", group_id="g1"))
            await _drain(plugin)
            assert context.provider.call_count == 3
            assert plugin.repo.count_raw("g1") == 0
            combined = "\n".join(context.provider.prompts)
            for i in range(1, 6):
                assert f"消息{i}" in combined
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_concurrent_message_not_lost_during_flush(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        class SlowProvider:
            def __init__(self):
                self.prompts = []
                self.call_count = 0
                self.last_prompt = None

            async def text_chat(self, prompt, contexts=None, **kw):
                self.call_count += 1
                self.prompts.append(prompt)
                self.last_prompt = prompt
                if self.call_count == 1:
                    started.set()
                    await release.wait()
                return types.SimpleNamespace(completion_text=reply)

        context = FakeContext(reply)
        context.provider = SlowProvider()
        plugin, _ = _build(
            tmp_path,
            context=context,
            topic_message_threshold=1,
        )
        try:
            await plugin.on_message(FakeEvent("第一条慢消息", group_id="g1"))
            await asyncio.wait_for(started.wait(), timeout=2)
            await plugin.on_message(FakeEvent("第二条新消息", group_id="g1"))
            release.set()
            await _drain(plugin)
            assert context.provider.call_count == 2
            assert plugin.repo.count_raw("g1") == 0
            combined = "\n".join(context.provider.prompts)
            assert "第一条慢消息" in combined
            assert "第二条新消息" in combined
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_flush_does_not_stack_retries(tmp_path):
    class FailingProvider:
        def __init__(self):
            self.call_count = 0
            self.last_prompt = None

        async def text_chat(self, prompt, contexts=None, **kw):
            self.call_count += 1
            self.last_prompt = prompt
            raise RuntimeError("llm down")

    async def run():
        context = FakeContext()
        context.provider = FailingProvider()
        plugin, _ = _build(
            tmp_path, context=context, topic_message_threshold=1
        )
        try:
            # 连续同步投递（不 await 其它让出事件循环的调用）只应触发一次 flush
            for i in range(1, 4):
                await plugin.on_message(FakeEvent(f"失败消息{i}", group_id="g1"))
            await _drain(plugin)
            assert context.provider.call_count == 1
            assert plugin.repo.count_raw("g1") == 3
            assert "g1" not in plugin._inflight_scopes

            # 失败后不自动重调度；下一条活跃消息（count>=threshold）再重试一次
            await plugin.on_message(FakeEvent("失败消息4", group_id="g1"))
            await _drain(plugin)
            assert context.provider.call_count == 2
            assert plugin.repo.count_raw("g1") == 4
            assert "g1" not in plugin._inflight_scopes
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_sweeper_skips_inflight_flush(tmp_path, monkeypatch):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        class SlowProvider:
            def __init__(self):
                self.call_count = 0
                self.last_prompt = None

            async def text_chat(self, prompt, contexts=None, **kw):
                self.call_count += 1
                self.last_prompt = prompt
                started.set()
                await release.wait()
                return types.SimpleNamespace(completion_text=reply)

        context = FakeContext(reply)
        context.provider = SlowProvider()
        plugin, _ = _build(tmp_path, context=context, topic_message_threshold=5)
        try:
            plugin.repo.append_raw("g1", "阻塞消息", "u1", "甲", time.time())
            plugin._request_flush("g1")
            await asyncio.wait_for(started.wait(), timeout=2)

            monkeypatch.setattr(plugin.ingest, "scopes_due_flush", lambda: ["g1"])
            for _ in range(3):
                plugin._schedule_due_flushes()
            assert context.provider.call_count == 1
            assert "g1" in plugin._inflight_scopes

            release.set()
            await _drain(plugin)
            assert context.provider.call_count == 1
            assert "g1" not in plugin._inflight_scopes
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_success_reschedules_backlog_and_threshold_after_flush(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        # 历史窗口 backlog：5 条消息、window=2 自动续跑 3 批
        plugin, context = _build(
            tmp_path / "backlog",
            reply=reply,
            topic_message_threshold=5,
            conversation_history_count=2,
        )
        try:
            for i in range(1, 6):
                await plugin.on_message(FakeEvent(f"消息{i}", group_id="g1"))
            await _drain(plugin)
            assert context.provider.call_count == 3
            assert plugin.repo.count_raw("g1") == 0
            combined = "\n".join(context.provider.prompts)
            for i in range(1, 6):
                assert f"消息{i}" in combined
        finally:
            await plugin.terminate()

        # 慢 flush 期间新消息不排队，但 flush 后按实际 count>=threshold 续跑
        started = asyncio.Event()
        release = asyncio.Event()

        class SlowProvider:
            def __init__(self):
                self.call_count = 0
                self.prompts = []
                self.last_prompt = None

            async def text_chat(self, prompt, contexts=None, **kw):
                self.call_count += 1
                self.prompts.append(prompt)
                self.last_prompt = prompt
                if self.call_count == 1:
                    started.set()
                    await release.wait()
                return types.SimpleNamespace(completion_text=reply)

        context2 = FakeContext(reply)
        context2.provider = SlowProvider()
        plugin2, _ = _build(
            tmp_path / "threshold", context=context2, topic_message_threshold=2
        )
        try:
            await plugin2.on_message(FakeEvent("第一条", group_id="g1"))
            await plugin2.on_message(FakeEvent("第二条", group_id="g1"))
            await asyncio.wait_for(started.wait(), timeout=2)
            assert "第一条" in context2.provider.prompts[0]
            assert "第二条" in context2.provider.prompts[0]

            await plugin2.on_message(FakeEvent("第三条", group_id="g1"))
            await plugin2.on_message(FakeEvent("第四条", group_id="g1"))
            assert context2.provider.call_count == 1
            assert "g1" in plugin2._inflight_scopes

            release.set()
            await _drain(plugin2)
            assert context2.provider.call_count == 2
            assert plugin2.repo.count_raw("g1") == 0
            combined2 = "\n".join(context2.provider.prompts)
            for text in ("第一条", "第二条", "第三条", "第四条"):
                assert text in combined2
        finally:
            await plugin2.terminate()

    asyncio.run(run())


def test_flush_empty_scope_and_inflight_race(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        class SlowProvider:
            def __init__(self):
                self.call_count = 0
                self.last_prompt = None

            async def text_chat(self, prompt, contexts=None, **kw):
                self.call_count += 1
                self.last_prompt = prompt
                started.set()
                await release.wait()
                return types.SimpleNamespace(completion_text=reply)

        context = FakeContext(reply)
        context.provider = SlowProvider()
        plugin, _ = _build(tmp_path, context=context, topic_message_threshold=5)
        try:
            # 空 scope：不得抛 UnboundLocalError，且不残留 inflight
            await plugin._flush("empty-scope", claimed=True)
            assert "empty-scope" not in plugin._inflight_scopes
            await plugin._flush("empty-scope")
            assert "empty-scope" not in plugin._inflight_scopes
            assert context.provider.call_count == 0

            # 已 in-flight scope 的重复 _flush(claimed=False) 立即返回且不清状态
            plugin.repo.append_raw("g1", "慢消息", "u1", "甲", time.time())
            plugin._request_flush("g1")
            await asyncio.wait_for(started.wait(), timeout=2)
            await plugin._flush("g1", claimed=False)
            assert "g1" in plugin._inflight_scopes
            assert context.provider.call_count == 1

            release.set()
            await _drain(plugin)
            assert context.provider.call_count == 1
            assert "g1" not in plugin._inflight_scopes
        finally:
            await plugin.terminate()

    asyncio.run(run())


def test_conf_schema_prompt_templates():
    schema_path = Path(__file__).resolve().parent.parent / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    generation = schema["memory_generation_prompt"]
    injection = schema["memory_injection_prompt"]
    assert generation["type"] == "text"
    assert generation["default"] == ""
    assert injection["type"] == "text"
    assert injection["default"] == ""
    for name in (
        "{persona}",
        "{known_elements}",
        "{active_sessions}",
        "{completed_summaries}",
        "{messages}",
    ):
        assert name in generation["hint"]
    assert "默认模板" in generation["hint"]
    for name in (
        "{impressions}",
        "{current_topics}",
        "{open_questions}",
        "{memories}",
    ):
        assert name in injection["hint"]
    assert "默认模板" in injection["hint"]


def test_generation_prompt_custom_reaches_llm(tmp_path):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        plugin, context = _build(
            tmp_path,
            reply=reply,
            memory_generation_prompt="CUSTOM-GEN\n{messages}",
        )
        try:
            plugin.repo.append_raw("g1", "测试消息", "u1", "张三", time.time())
            await plugin.formation.flush_scope("g1", time.time())
            prompt = context.provider.last_prompt
            assert prompt is not None
            assert prompt.startswith("CUSTOM-GEN")
            assert "[1] 张三(u1): 测试消息" in prompt
            assert "JSON 格式" in prompt
            assert "max_session_rounds" in prompt
        finally:
            await plugin.terminate()

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad_template",
    [
        "缺少消息占位符\n{persona}",
        "含未知占位符\n{unknown}\n{messages}",
    ],
)
def test_generation_prompt_invalid_falls_back_with_warning(
    tmp_path, caplog, bad_template
):
    reply = json.dumps({"sessions": []}, ensure_ascii=False)

    async def run():
        with caplog.at_level(logging.WARNING, logger="tests.astrbot"):
            plugin, context = _build(
                tmp_path,
                reply=reply,
                memory_generation_prompt=bad_template,
            )
            try:
                plugin.repo.append_raw("g1", "测试消息", "u1", "张三", time.time())
                await plugin.formation.flush_scope("g1", time.time())
                prompt = context.provider.last_prompt
                assert prompt is not None
                assert prompt.startswith("你是记忆整理模块。")
            finally:
                await plugin.terminate()

    asyncio.run(run())
    assert any(
        "memory_generation_prompt" in rec.getMessage()
        and "回退内置默认模板" in rec.getMessage()
        for rec in caplog.records
    )


def test_injection_prompt_custom_reaches_request(tmp_path):
    async def run_custom():
        plugin, _ = _build(
            tmp_path,
            memory_injection_prompt="注入前缀\n{memories}",
        )
        try:
            now = time.time()
            plugin.repo.upsert_memory(
                Memory(
                    id="m1",
                    scope_id="g1",
                    content="火锅店聚餐",
                    created_at=now,
                    last_accessed=now,
                )
            )
            req = FakeReq()
            await plugin.on_llm_request(
                FakeEvent("火锅店", group_id="g1", sender_name="张三"), req
            )
            assert len(req.extra_user_content_parts) == 1
            text = req.extra_user_content_parts[0].text
            assert "注入前缀" in text
            assert "【相关记忆】" in text
            assert "火锅店聚餐" in text
            assert "【人物印象】" not in text
        finally:
            await plugin.terminate()

    async def run_impressions_only():
        root = tmp_path / "impressions"
        root.mkdir()
        plugin, _ = _build(root, memory_injection_prompt="{impressions}")
        try:
            plugin.repo.upsert_impression("g1", "小明", 0.8, "靠谱", time.time())
            req = FakeReq()
            await plugin.on_llm_request(
                FakeEvent("火锅店", group_id="g1", sender_name="张三"), req
            )
            assert len(req.extra_user_content_parts) == 1
            text = req.extra_user_content_parts[0].text
            assert "【人物印象】" in text
            assert "【相关记忆】" not in text
        finally:
            await plugin.terminate()

    asyncio.run(run_custom())
    asyncio.run(run_impressions_only())


def test_injection_prompt_invalid_falls_back_with_warning(tmp_path, caplog):
    async def run():
        with caplog.at_level(logging.WARNING, logger="tests.astrbot"):
            plugin, _ = _build(tmp_path, memory_injection_prompt="{bad}")
            try:
                plugin.repo.upsert_impression(
                    "g1", "小明", 0.8, "靠谱", time.time()
                )
                req = FakeReq()
                await plugin.on_llm_request(
                    FakeEvent("火锅店", group_id="g1", sender_name="张三"), req
                )
                assert len(req.extra_user_content_parts) == 1
                text = req.extra_user_content_parts[0].text
                assert "【人物印象】" in text
            finally:
                await plugin.terminate()

    asyncio.run(run())
    assert any(
        "memory_injection_prompt" in rec.getMessage()
        and "回退内置默认模板" in rec.getMessage()
        for rec in caplog.records
    )


def test_custom_injection_without_memories_dedupes_same_request(tmp_path):
    async def run():
        plugin, _ = _build(tmp_path, memory_injection_prompt="{impressions}")
        try:
            plugin.repo.upsert_impression(
                "g1", "小明", 0.8, "靠谱", time.time()
            )
            ev = FakeEvent("火锅店", group_id="g1", sender_name="张三")
            req = FakeReq()
            await plugin.on_llm_request(ev, req)
            await plugin.on_llm_request(ev, req)
            assert len(req.extra_user_content_parts) == 1
            text = req.extra_user_content_parts[0].text
            assert "【人物印象】" in text
            assert "【相关记忆】" not in text
        finally:
            await plugin.terminate()

    asyncio.run(run())
