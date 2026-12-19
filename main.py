"""
Memora Connect 插件主文件（薄装配层）。

只做装配、事件门控、scope 解析与 AstrBot API 适配；
所有 @filter.* 处理器必须留在本模块（AstrBot 按模块绑定 handler）。
"""

import asyncio
import inspect
import json
import os
import time

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageEventResult, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools, register
from astrbot.core.agent.message import TextPart

from .application.formation import FormationService
from .application.ingest import IngestService
from .application.recall import RecallService
from .domain.models import CATEGORIES, Memory, score_verbal
from .memory.visualization import generate_graph_image
from .storage.migrate_v1 import migrate_v1
from .storage.repository import MemoryRepository, new_id
from .web.api import MemoryWebAPI

_COMMAND_PREFIXES = ("/", "!", "！")


def _provider_config(provider) -> dict:
    config = getattr(provider, "provider_config", None)
    return config if isinstance(config, dict) else {}


def _provider_meta(provider):
    try:
        meta = getattr(provider, "meta", None)
        if callable(meta):
            return meta()
    except Exception:  # noqa: BLE001
        return None
    return meta


def _meta_value(meta, key: str) -> str:
    if meta is None:
        return ""
    try:
        value = meta.get(key) if isinstance(meta, dict) else getattr(meta, key, None)
    except Exception:  # noqa: BLE001
        return ""
    return "" if value is None else str(value)


def _legacy_provider_aliases(provider) -> set[str]:
    config = _provider_config(provider)
    meta = _provider_meta(provider)
    try:
        provider_id = getattr(provider, "id", None)
        provider_name = getattr(provider, "name", None)
        provider_model = getattr(provider, "model", None)
        if callable(provider_model):
            provider_model = provider_model()
    except Exception:  # noqa: BLE001
        provider_id = provider_name = provider_model = None
    if not provider_model:
        try:
            get_model = getattr(provider, "get_model", None)
            provider_model = get_model() if callable(get_model) else None
        except Exception:  # noqa: BLE001
            provider_model = None
    values = [
        config.get("id"),
        config.get("type"),
        config.get("provider_source_id"),
        config.get("provider"),
        config.get("model"),
        config.get("embedding_model"),
        config.get("name"),
        provider_id,
        provider_name,
        provider_model,
        _meta_value(meta, "id"),
        _meta_value(meta, "model"),
        _meta_value(meta, "type"),
        _meta_value(meta, "name"),
    ]
    return {
        str(value).strip().lower()
        for value in values
        if value is not None and str(value).strip()
    }


def _find_legacy_provider(raw: str, candidates):
    target = str(raw or "").strip().lower()
    if not target:
        return None
    providers = list(candidates or [])
    for provider in providers:
        provider_id = str(_provider_config(provider).get("id") or "").strip().lower()
        if provider_id and provider_id == target:
            return provider
    for provider in providers:
        if target in _legacy_provider_aliases(provider):
            return provider
    if target == "openai":
        for provider in providers:
            config = _provider_config(provider)
            meta_type = _meta_value(_provider_meta(provider), "type").strip().lower()
            adapter_type = str(config.get("type") or "").strip().lower()
            provider_field = str(config.get("provider") or "").strip().lower()
            if (
                meta_type.startswith("openai")
                or adapter_type.startswith("openai")
                or provider_field == "openai"
            ):
                return provider
    return None


def _is_chat_provider(provider) -> bool:
    return provider is not None and callable(getattr(provider, "text_chat", None))


def _is_embedding_provider(provider) -> bool:
    return provider is not None and callable(getattr(provider, "get_embedding", None))


@register(
    "astrbot_plugin_memora_connect",
    "qa296",
    "赋予AI模仿人类的记忆和印象能力。从对话自动沉淀记忆、人物与关系图谱，请求时按相关度召回注入，好感度独立追踪",
    "0.7.0",
    "https://github.com/qa296/astrbot_plugin_memora_connect",
)
class MemoraConnectPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.cfg = config
        data_dir = StarTools.get_data_dir() / "memora_connect"
        os.makedirs(data_dir, exist_ok=True)
        self.data_dir = str(data_dir)

        self.repo = MemoryRepository(str(data_dir / "memora.db"))
        migrate_v1(str(data_dir), self.repo)
        self._warn_legacy_scope_data()

        self.ingest = IngestService(
            self.repo,
            exclude_keywords=list(config.get("exclude_keywords") or []),
            flush_threshold=int(config.get("topic_message_threshold", 20)),
            idle_seconds=float(config.get("formation_idle_flush_seconds", 60)),
        )
        self.formation = FormationService(
            self.repo,
            self._ask_llm,
            max_session_rounds=int(config.get("max_session_rounds", 5)),
            recent_completed_count=int(
                config.get("recent_completed_sessions_count", 5)
            ),
            history_count=int(config.get("conversation_history_count", 24)),
            persona_fn=self._persona_text,
        )
        self.recall = RecallService(
            self.repo,
            weights={
                "kw": float(config.get("recall_weight_keyword", 0.2)),
                "emb": float(config.get("recall_weight_semantic", 0.6)),
                "graph": float(config.get("recall_weight_graph", 0.2)),
            },
            threshold=float(config.get("memory_injection_threshold", 0.3)),
            max_injected=int(config.get("max_injected_memories", 5)),
            half_life_hours=float(config.get("recency_half_life_hours", 72)),
            enable_embedding=bool(config.get("enable_embedding_recall", False)),
            embed_fn=self._get_embedding,
        )

        self._flush_locks: dict[str, asyncio.Lock] = {}
        self._background_tasks: set[asyncio.Task] = []
        self._inflight_scopes: set[str] = set()
        self._stopping = False
        self._sweeper_task = asyncio.create_task(self._sweeper_loop())

        try:
            self.web_api = MemoryWebAPI(self.repo, context)
            self.web_api.register()
        except Exception as e:
            self.web_api = None
            logger.error(f"注册 Plugin Page API 失败: {e}", exc_info=True)

        logger.info(f"Memora Connect v2 就绪：{self.repo.db_path}")

    def _warn_legacy_scope_data(self) -> None:
        """关闭隔离时提示旧版非 default scope 历史不会自动合并。"""
        if self.cfg.get("enable_group_isolation", True):
            return
        try:
            extra_scopes = sorted(self.repo.all_scope_ids() - {"default"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"检测旧版遗留 scope 数据失败: {e}")
            return
        if not extra_scopes:
            return
        sample = ", ".join(extra_scopes[:10])
        logger.warning(
            "检测到旧版遗留的非 default scope（可能来自旧版群聊历史/"
            f"sessions/raw_messages）：{sample}。关闭隔离后群聊改为共用 default，"
            "旧历史不会自动合并；如需访问旧群记忆可恢复 "
            "enable_group_isolation=true 或备份后自行迁移 scope_id"
        )

    async def _resolve_chat_provider(self, umo=None):
        raw = str(self.cfg.get("llm_provider", "") or "").strip()
        if raw:
            get_by_id = getattr(self.context, "get_provider_by_id", None)
            provider = get_by_id(raw) if callable(get_by_id) else None
            if _is_chat_provider(provider):
                return provider
            get_all = getattr(self.context, "get_all_providers", None)
            candidates = list(get_all() or []) if callable(get_all) else []
            provider = _find_legacy_provider(raw, candidates)
            if _is_chat_provider(provider):
                return provider
            logger.warning(
                f"llm_provider={raw!r} 找不到可用对话模型，回退默认对话模型"
            )
        get_async = getattr(self.context, "get_using_provider_async", None)
        if callable(get_async):
            return await get_async(umo=umo)
        return self.context.get_using_provider(umo)

    def _resolve_embedding_provider(self):
        raw = str(self.cfg.get("embedding_provider", "") or "").strip()
        get_all = getattr(self.context, "get_all_embedding_providers", None)
        if raw:
            get_by_id = getattr(self.context, "get_provider_by_id", None)
            provider = get_by_id(raw) if callable(get_by_id) else None
            if _is_embedding_provider(provider):
                return provider
            candidates = list(get_all() or []) if callable(get_all) else []
            provider = _find_legacy_provider(raw, candidates)
            if _is_embedding_provider(provider):
                return provider
            logger.warning(
                f"embedding_provider={raw!r} 找不到可用嵌入模型，跳过语义召回"
            )
            return None
        candidates = list(get_all() or []) if callable(get_all) else []
        return candidates[0] if candidates else None

    async def _ask_llm(self, prompt: str) -> str:
        provider = await self._resolve_chat_provider()
        if provider is None:
            raise RuntimeError("无可用 LLM 提供商（检查 llm_provider 配置）")
        response = await provider.text_chat(prompt=prompt, contexts=[])
        return getattr(response, "completion_text", "") or ""

    async def _get_embedding(self, text: str) -> list[float]:
        provider = self._resolve_embedding_provider()
        if not _is_embedding_provider(provider):
            return []
        try:
            result = await provider.get_embedding(text)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"嵌入模型调用失败，跳过语义召回: {e}")
            return []
        if not isinstance(result, list) or not result:
            logger.warning("嵌入模型返回为空或格式异常，跳过语义召回")
            return []
        vector: list[float] = []
        for value in result:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                logger.warning("嵌入模型返回格式异常，跳过语义召回")
                return []
            vector.append(float(value))
        return vector

    async def _persona_text(self) -> str:
        if not self.cfg.get("enable_persona_injection_in_memory_generation", True):
            return ""
        try:
            pm = getattr(self.context, "persona_manager", None)
            if pm is None:
                return ""
            getter = getattr(pm, "get_default_persona_v3", None)
            if not callable(getter):
                return ""
            persona = getter()
            if inspect.isawaitable(persona):
                persona = await persona
            if persona is None:
                return ""
            if isinstance(persona, dict):
                return str(persona.get("prompt", "") or "")
            return str(getattr(persona, "prompt", "") or "")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"读取默认人格失败，跳过人格注入: {e}")
            return ""

    def resolve_scope(self, event: AstrMessageEvent) -> str:
        """关闭隔离时全部共用 default；开启时群聊=群号、私聊=u:{sender_id}。"""
        if not self.cfg.get("enable_group_isolation", True):
            return "default"
        group_id = event.get_group_id() or ""
        if group_id:
            return str(group_id)
        return f"u:{event.get_sender_id() or ''}"

    def _memorable(self, event: AstrMessageEvent) -> bool:
        if event.is_private_chat():
            return True
        if str(self.cfg.get("group_chat_memory_mode", "at_only") or "at_only").strip().lower() == "all":
            return True
        return bool(getattr(event, "is_at_or_wake_command", False))

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks = [t for t in self._background_tasks if not t.done()]
        self._background_tasks.append(task)

    def _flush_lock(self, scope_id: str) -> asyncio.Lock:
        lock = self._flush_locks.get(scope_id)
        if lock is None:
            lock = asyncio.Lock()
            self._flush_locks[scope_id] = lock
        return lock

    def _request_flush(self, scope_id: str) -> None:
        """同步标记 scope 并后台 flush；已在 in-flight 时不重复排队。"""
        if self._stopping or scope_id in self._inflight_scopes:
            return
        self._inflight_scopes.add(scope_id)
        self._spawn(self._flush(scope_id, claimed=True))

    async def _flush(self, scope_id: str, *, claimed: bool = False) -> None:
        if not claimed:
            if scope_id in self._inflight_scopes:
                return
            self._inflight_scopes.add(scope_id)
        ok = False
        stats: dict = {}
        try:
            async with self._flush_lock(scope_id):
                if self.repo.count_raw(scope_id) == 0:
                    return
                try:
                    stats = await self.formation.flush_scope(scope_id, time.time())
                    ok = isinstance(stats, dict) and not stats.get("error")
                    logger.info(f"记忆整理完成 scope={scope_id}: {stats}")
                except Exception as e:
                    logger.warning(f"记忆整理失败 scope={scope_id}: {e}")
                    ok = False
                    stats = {}
                finally:
                    self.ingest.mark_flushed(scope_id)
        finally:
            self._inflight_scopes.discard(scope_id)
            # 失败不自动重调度（保留 raw，由后续新消息或空闲 sweeper 重试）；
            # 成功后仍有超阈值积压或历史窗口 backlog 时立即续跑。
            if ok and not self._stopping:
                remaining = self.repo.count_raw(scope_id)
                if remaining > 0 and (
                    remaining >= self.ingest.flush_threshold
                    or bool(stats.get("backlog"))
                ):
                    self._request_flush(scope_id)

    def _schedule_due_flushes(self) -> None:
        for scope in self.ingest.scopes_due_flush():
            if scope not in self._inflight_scopes:
                self._request_flush(scope)

    async def _sweeper_loop(self) -> None:
        """空闲触发：沉默超过阈值的 scope 定期 flush。"""
        try:
            while not self._stopping:
                await asyncio.sleep(10)
                try:
                    self._schedule_due_flushes()
                except Exception as e:
                    logger.warning(f"空闲整理调度失败: {e}")
        except asyncio.CancelledError:
            pass

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent):
        if not self.cfg.get("enable_memory_system", True):
            return
        if not self._memorable(event):
            return
        message = (event.message_str or "").strip()
        if not message or message.startswith(_COMMAND_PREFIXES):
            return
        if self.ingest.is_blocked(message):
            return

        scope = self.resolve_scope(event)
        try:
            should_flush = self.ingest.accept(
                scope,
                message,
                str(event.get_sender_id() or ""),
                str(getattr(event, "get_sender_name", lambda: "")() or ""),
            )
            if should_flush:
                self._request_flush(scope)
        except Exception as e:
            logger.warning(f"消息入站失败: {e}")

    @filter.on_llm_request(priority=999)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self.cfg.get("enable_memory_system", True):
            return
        if not self._memorable(event):
            return
        query = (event.message_str or "").strip()
        if not query:
            return
        try:
            scope = self.resolve_scope(event)
            sender_name = str(getattr(event, "get_sender_name", lambda: "")() or "")
            injection = await self.recall.build_injection(
                scope, query, sender_name, time.time()
            )
            if injection and not any(
                "【相关记忆】" in getattr(p, "text", "")
                for p in req.extra_user_content_parts
            ):
                req.extra_user_content_parts.append(
                    TextPart(text=injection).mark_as_temp()
                )
        except Exception as e:
            logger.error(f"LLM请求记忆召回失败: {e}", exc_info=True)

    async def terminate(self):
        self._stopping = True
        for task in list(self._background_tasks):
            task.cancel()
        if self._sweeper_task:
            self._sweeper_task.cancel()
            try:
                await self._sweeper_task
            except asyncio.CancelledError:
                pass
        try:
            self.repo.close()
        except Exception:
            pass
        logger.info("Memora Connect v2 已安全关闭")

    @filter.command_group("记忆")
    def memory(self):
        """记忆管理指令组"""
        pass

    @memory.command("回忆")
    async def memory_recall(self, event: AstrMessageEvent, keyword: str = ""):
        if not self.cfg.get("enable_memory_system", True):
            yield event.plain_result("记忆系统已禁用。")
            return
        scope = self.resolve_scope(event)
        if not keyword:
            mems = self.repo.list_memories(scope, limit=10)
        else:
            fused = await self.recall.recall(scope, keyword, time.time())
            mems = [c.memory for c in fused]
        if not mems:
            yield event.plain_result("没有找到相关记忆。")
            return
        lines = ["🔍 找到以下记忆："]
        for i, m in enumerate(mems[:10], 1):
            date = time.strftime("%Y-%m-%d", time.localtime(m.created_at))
            detail = f" —— {m.details}" if m.details else ""
            lines.append(f"{i}. ({date}) {m.content}{detail} [ID:{m.id}]")
        yield event.plain_result("\n".join(lines))

    @memory.command("删除")
    async def memory_delete(self, event: AstrMessageEvent, memory_id: str):
        if not self.cfg.get("enable_memory_system", True):
            yield event.plain_result("记忆系统已禁用。")
            return
        scope = self.resolve_scope(event)
        mem = self.repo.get_memory(memory_id.strip())
        if mem is None or mem.scope_id != scope:
            yield event.plain_result(f"未找到记忆: {memory_id}")
            return
        self.repo.delete_memory(mem.id)
        yield event.plain_result(f"✅ 记忆已删除: {mem.content[:30]}")

    @memory.command("状态")
    async def memory_status(self, event: AstrMessageEvent):
        if not self.cfg.get("enable_memory_system", True):
            yield event.plain_result("记忆系统已禁用。")
            return
        scope = self.resolve_scope(event)
        stats = self.repo.stats(scope)
        yield event.plain_result(
            "\n".join(
                [
                    "📊 记忆系统状态 (Memora Connect v2)",
                    f"当前空间: {scope or 'default'}",
                    f"记忆数量: {stats['memories']}",
                    f"要素数量: {stats['elements']}",
                    f"关系数量: {stats['connections']}",
                    f"印象数量: {stats['impressions']}",
                    f"话题数量: {stats['sessions']}",
                    f"数据库: {self.repo.db_path}",
                ]
            )
        )

    @memory.command("印象")
    async def memory_impression(self, event: AstrMessageEvent, name: str):
        if not self.cfg.get("enable_memory_system", True):
            yield event.plain_result("记忆系统已禁用。")
            return
        scope = self.resolve_scope(event)
        imp = self.repo.get_impression(scope, name.strip())
        parts = [f"📝 {name} 的印象摘要:"]
        if imp is not None:
            parts.append(f"   印象: {imp.summary or '无'}")
            parts.append(f"   好感度: {score_verbal(imp.score)} ({imp.score:.2f})")
            parts.append(
                f"   更新时间: {time.strftime('%Y-%m-%d %H:%M', time.localtime(imp.updated_at))}"
            )
        else:
            parts.append(f"   尚未建立对 {name} 的印象")
        elem = next(
            (e for e in self.repo.list_elements(scope) if e.name == name.strip()), None
        )
        related = (
            self.repo.get_element_memories(elem.id, limit=5, scope_id=scope)
            if elem
            else []
        )
        if related:
            parts.append("\n📚 相关记忆:")
            for i, m in enumerate(related, 1):
                parts.append(f"   {i}. {m.content}")
        else:
            parts.append(f"\n📚 暂无关于 {name} 的相关记忆")
        yield event.plain_result("\n".join(parts))

    @memory.command("图谱")
    async def memory_graph(self, event: AstrMessageEvent, layout_style: str = "auto"):
        """生成记忆图谱可视化图片

        Args:
            layout_style(string): 布局风格，可选 auto/force_directed/circular/kamada_kawai/spectral/community/hierarchical
        """
        if not self.cfg.get("enable_memory_system", True):
            yield event.plain_result("记忆系统已禁用。")
            return
        scope = self.resolve_scope(event)
        yield event.plain_result(f"🔄 正在生成记忆图谱（布局风格: {layout_style}），请稍候...")
        try:
            image_path = await generate_graph_image(
                self.repo, scope, os.path.join(self.data_dir, "graphs"), layout_style
            )
        except Exception as e:
            logger.error(f"生成记忆图谱失败: {e}", exc_info=True)
            image_path = None
        if image_path:
            try:
                yield event.image_result(image_path)
            except Exception as e:
                logger.error(f"发送图片失败: {e}")
                yield event.plain_result(f"✅ 图谱已生成：{image_path}")
        else:
            yield event.plain_result(
                "❌ 图谱生成失败：记忆数据为空，或未安装 networkx/matplotlib。"
            )

    async def add_memory_api(self, content: str, theme: str = "", group_id: str = "",
                             details: str = "", participants: str = "",
                             location: str = "", emotion: str = "", tags: str = "",
                             elements: str = "") -> str | None:
        scope = group_id or "default"
        if not content:
            return None
        participants_text = str(participants or "")
        theme_text = theme or ""
        location_text = location or ""
        tags_text = tags or ""
        details_text = details or ""
        emotion_text = emotion or ""
        now = time.time()
        participant_list: list[str] = []
        for p in participants_text.replace("，", ",").split(","):
            p = p.strip()
            if p and p not in participant_list:
                participant_list.append(p)
        names: list[tuple[str, str]] = []
        if elements:
            try:
                parsed = json.loads(elements) if isinstance(elements, str) else elements
                for el in parsed if isinstance(parsed, list) else []:
                    if isinstance(el, dict) and str(el.get("name", "")).strip():
                        name = str(el["name"]).strip()
                        cat = str(el.get("category", "trait")).strip()
                        cat = cat if cat in CATEGORIES else "trait"
                        names.append((name, cat))
                        if cat == "person" and name not in participant_list:
                            participant_list.append(name)
            except Exception:
                pass
        if not names:
            for raw, cat in ((participants_text, "person"),
                             (location_text, "place"),
                             (tags_text, "trait"), (theme_text, "trait")):
                names.extend(
                    (p.strip(), cat)
                    for p in raw.replace("，", ",").split(",")
                    if p.strip()
                )
        memory = Memory(id=new_id("mem"), scope_id=scope, content=content,
                        details=details_text, emotion=emotion_text,
                        participants=participant_list, created_at=now,
                        last_accessed=now)
        self.repo.upsert_memory(memory)
        for name, cat in names:
            elem = self.repo.get_or_create_element(scope, name, cat, now)
            self.repo.link_memory_element(memory.id, elem.id, "")
        return memory.id

    async def recall_memories_api(self, keyword: str, group_id: str = "") -> list:
        scope = group_id or "default"
        fused = await self.recall.recall(scope, keyword, time.time())
        return [c.memory.__dict__ for c in fused]

    async def record_impression_api(self, person_name: str, summary: str,
                                    score: float | None, details: str = "",
                                    group_id: str = "") -> bool:
        scope = group_id or "default"
        person = (person_name or "").strip()
        summary_text = (summary or "").strip()
        details_text = (details or "").strip()
        if not person or not summary_text:
            return False
        current = self.repo.get_impression(scope, person)
        new_score = max(0.0, min(1.0, float(score))) if score is not None else (
            current.score if current else 0.5
        )
        if details_text:
            summary_text = f"{summary_text}（{details_text}）"
        now = time.time()
        self.repo.upsert_impression(scope, person, new_score, summary_text, now)
        self.repo.get_or_create_element(scope, person, "person", now)
        return True

    async def get_impression_summary_api(self, person_name: str,
                                         group_id: str = "") -> dict | None:
        imp = self.repo.get_impression(group_id or "default", person_name)
        if imp is None:
            return None
        return {"score": imp.score, "summary": imp.summary,
                "last_updated": imp.updated_at}

    async def adjust_impression_score_api(self, person_name: str, delta: float,
                                          group_id: str = "") -> float | None:
        return self.repo.adjust_impression(
            group_id or "default", person_name, float(delta), time.time()
        )

    @filter.llm_tool(name="create_memory")
    async def create_memory_tool(
        self,
        event: AstrMessageEvent,
        content: str,
        theme: str = None,
        elements: str = "",
        details: str = "",
        emotion: str = "",
        confidence: str = "0.7",
        participants: str = "",
        location: str = "",
        tags: str = "",
    ) -> MessageEventResult:
        """通过LLM调用创建记忆(必须传入完整参数！！！)

        Args:
            content(string): 需要记录的完整对话内容
            theme(string): 核心关键词，用逗号分隔（优先使用elements）
            elements(string): 记忆元素JSON数组，格式如 [{"name":"张三","category":"person","role":"subject"}]，category可选: person/object/place/action/trait
            details(string): 具体细节和背景信息
            emotion(string): 情感色彩
            confidence(number): 置信度，0-1之间的数值
            participants(string): 涉及的人物，用逗号分隔
            location(string): 相关场景或地点
            tags(string): 分类标签
        """
        if not self.cfg.get("enable_memory_system", True):
            return "记忆系统已禁用。"
        if not content or not content.strip():
            return "创建记忆失败：内容为空"
        scope = self.resolve_scope(event)
        try:
            confidence_float = max(0.0, min(1.0, float(confidence)))
        except (ValueError, TypeError):
            confidence_float = 0.7
        memory_id = await self.add_memory_api(
            content=content.strip(),
            theme=theme or "",
            group_id=scope,
            details=details,
            participants=participants,
            location=location,
            emotion=emotion,
            tags=tags,
            elements=elements,
        )
        if memory_id:
            self.repo.update_memory_fields(memory_id, strength=confidence_float)
            return f"记忆创建成功,内容为:{content}"
        return "记忆创建失败"

    @filter.llm_tool(name="recall_memory")
    async def recall_memory_tool(
        self, event: AstrMessageEvent, keyword: str
    ) -> MessageEventResult:
        """召回所有相关记忆，包括联想记忆

        Args:
            keyword(string): 要查询的关键词或内容
        """
        if not self.cfg.get("enable_memory_system", True):
            return "记忆系统已禁用。"
        if not keyword or not keyword.strip():
            return "没有相关记忆"
        scope = self.resolve_scope(event)
        try:
            fused = await self.recall.recall(scope, keyword.strip(), time.time())
        except Exception as e:
            logger.error(f"记忆召回工具失败：{e}")
            return "记忆召回失败"
        if not fused:
            return "没有相关记忆"
        lines = ["记忆召回结果:"]
        for i, cand in enumerate(fused, 1):
            m = cand.memory
            date = time.strftime("%Y-%m-%d", time.localtime(m.created_at))
            lines.append(f"{i}. [ID:{m.id}] ({date}) {m.content}")
        lines.append("提示：如果记忆已过时允许删除记忆")
        return "\n".join(lines)

    @filter.llm_tool(name="delete_memory")
    async def delete_memory_tool(
        self, event: AstrMessageEvent, memory_id: str, reason: str = ""
    ) -> MessageEventResult:
        """删除指定记忆

        Args:
            memory_id(string): 需要删除的记忆ID
            reason(string): 删除原因或说明
        """
        if not self.cfg.get("enable_memory_system", True):
            return "记忆系统已禁用。"
        scope = self.resolve_scope(event)
        mem = self.repo.get_memory(memory_id.strip())
        if mem is None or mem.scope_id != scope:
            return f"未找到记忆: {memory_id}"
        self.repo.delete_memory(mem.id)
        logger.info(f"LLM工具删除记忆：{mem.id} 原因:{reason}")
        return f"记忆已删除: {mem.id}"

    @filter.llm_tool(name="adjust_impression")
    async def adjust_impression_tool(
        self, event: AstrMessageEvent, person_name: str, delta: str, reason: str = ""
    ) -> MessageEventResult:
        """调整对某人的印象和好感度

        Args:
            person_name(string): 人物名称
            delta(number): 好感度调整量，可正可负
            reason(string): 调整原因和详细信息
        """
        if not self.cfg.get("enable_memory_system", True):
            return "记忆系统已禁用。"
        person = (person_name or "").strip()
        if not person:
            return "调整印象失败：参数不完整"
        try:
            delta_float = float(delta)
        except (ValueError, TypeError):
            return "调整印象失败：delta 参数无效"
        scope = self.resolve_scope(event)
        now = time.time()
        new_score = self.repo.adjust_impression(scope, person, delta_float, now)
        reason_text = (reason or "").strip()
        if reason_text:
            existing = self.repo.get_impression(scope, person)
            old_summary = (existing.summary if existing else "").strip()
            if old_summary:
                summary = f"{old_summary}；调整原因：{reason_text}"
            else:
                summary = f"调整对{person}的印象：{reason_text}"
            self.repo.upsert_impression(scope, person, new_score, summary, now)
        return f"调整印象成功，{person} 的好感度为 {new_score:.2f}"

    @filter.llm_tool(name="record_impression")
    async def record_impression_tool(
        self,
        event: AstrMessageEvent,
        person_name: str,
        summary: str,
        score: str = None,
        details: str = "",
    ) -> MessageEventResult:
        """记录或更新对某人的印象

        Args:
            person_name(string): 人物名称
            summary(string): 印象摘要描述
            score(number): 好感度分数 (0-1)，可选
            details(string): 详细信息和背景
        """
        if not self.cfg.get("enable_memory_system", True):
            return "记忆系统已禁用。"
        if not person_name.strip() or not summary.strip():
            return "记录印象失败：参数不完整"
        scope = self.resolve_scope(event)
        score_float = None
        if score is not None:
            try:
                score_float = max(0.0, min(1.0, float(score)))
            except (ValueError, TypeError):
                score_float = None
        current = self.repo.get_impression(scope, person_name.strip())
        final_score = score_float if score_float is not None else (
            current.score if current else 0.5
        )
        text = summary.strip()
        if details.strip():
            text = f"{text}（{details.strip()}）"
        self.repo.upsert_impression(scope, person_name.strip(), final_score, text, time.time())
        self.repo.get_or_create_element(scope, person_name.strip(), "person", time.time())
        return f"记录印象成功，{person_name} 的好感度为 {final_score:.2f}"