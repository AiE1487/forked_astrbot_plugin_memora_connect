"""
记忆形成管线：组装 prompt → LLM 批量分析 → 解析重试 → 落库。

LLM 经 `ask` 回调注入，本模块与 astrbot 解耦。
"""

from __future__ import annotations

import inspect
import logging
import re
from typing import Awaitable, Callable

from ..domain.models import CATEGORIES, CATEGORY_NAMES, Memory, Session
from ..domain.scoring import build_analysis_prompt, parse_analysis
from ..storage.repository import MemoryRepository, new_id

logger = logging.getLogger("memora.formation")

# JSON "strength" 文案 → 显著度系数（memory.strength 回归本职，与好感度解耦）
_STRENGTH_MAP = {"max": 1.0, "high": 0.85, "normal": 0.65}

DEFAULT_CONFIDENCE = 0.8

_STATUSES = ("ongoing", "completed", "open_question")

_CATEGORY_ALIASES = {name: key for key, name in CATEGORY_NAMES.items()}


def _clamp01(v, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return max(0.05, min(1.0, f))


def _normalize_status(raw: object, rounds: int, max_rounds: int) -> str:
    """归一化会话状态：strip 后只接受既定状态；ongoing 达到最大轮次强制完结。"""
    status = str(raw or "ongoing").strip()
    if status not in _STATUSES:
        status = "ongoing"
    if status == "ongoing" and rounds >= max_rounds:
        status = "completed"
    return status


def _normalize_category(raw: object) -> str | None:
    """归一化要素类别：英文 CATEGORIES 原样，中文类别名映射为英文，其他返回 None。"""
    text = str(raw or "").strip()
    if text in CATEGORIES:
        return text
    return _CATEGORY_ALIASES.get(text)


def _as_str_list(
    value: object,
    *,
    split_commas: bool = False,
    max_items: int | None = None,
) -> list[str]:
    """把 LLM 返回的列表/字符串字段归一化为去重字符串列表，非法类型视为空。"""
    if isinstance(value, (list, tuple)):
        raw_items: list = list(value)
    elif isinstance(value, str):
        raw_items = re.split(r"[，,]", value) if split_commas else [value]
    else:
        return []
    out: list[str] = []
    for item in raw_items:
        if item is None or isinstance(item, (dict, list, tuple, set)):
            continue
        text = str(item).strip()
        if not text or text in out:
            continue
        out.append(text)
        if max_items is not None and len(out) >= max_items:
            break
    return out


class FormationService:
    def __init__(
        self,
        repo: MemoryRepository,
        ask: Callable[[str], Awaitable[str]],
        *,
        max_session_rounds: int = 5,
        recent_completed_count: int = 5,
        history_count: int = 24,
        persona_fn: Callable[[], Awaitable[str] | str] | None = None,
    ) -> None:
        self.repo = repo
        self.ask = ask
        self.max_session_rounds = max(1, int(max_session_rounds))
        self.recent_completed_count = max(1, int(recent_completed_count))
        self.history_count = max(1, int(history_count))
        self.persona_fn = persona_fn

    async def flush_scope(self, scope_id: str, now: float) -> dict:
        """分析一个 scope 的缓冲并落库。返回统计供日志/指令展示。"""
        messages = self.repo.list_raw(scope_id, self.history_count)
        if not messages:
            return {"messages": 0}

        prompt = await self._build_prompt(scope_id, messages)
        raw = await self._ask_with_retry(prompt)
        data = parse_analysis(raw)
        if data is None:
            logger.warning("形成分析解析失败（重试后仍失败），scope=%s", scope_id)
            return {"messages": len(messages), "error": "parse_failed"}

        processed_seqs = [m["seq"] for m in messages]
        stats = self._apply(data.get("sessions") or [], scope_id, now)
        stats["messages"] = len(messages)
        self.repo.delete_raw_seqs(scope_id, processed_seqs)
        stats["raw_remaining"] = self.repo.count_raw(scope_id)
        stats["backlog"] = (
            self.repo.count_raw_before(scope_id, min(processed_seqs)) > 0
        )
        return stats

    async def _build_prompt(self, scope_id: str, messages: list[dict]) -> str:
        known: dict[str, list[str]] = {}
        for elem in self.repo.list_elements(scope_id):
            category = _normalize_category(elem.category) or "trait"
            known.setdefault(category, []).append(elem.name)
        active = [
            {"id": s.id, "topic": s.topic, "rounds": s.rounds, "summary": s.summary}
            for s in self.repo.list_sessions(scope_id)
            if s.status in ("ongoing", "open_question")
        ]
        completed = [
            s.summary
            for s in self.repo.list_sessions(
                scope_id, status="completed", limit=self.recent_completed_count
            )
            if s.summary
        ]
        persona_text = ""
        if self.persona_fn:
            try:
                result = self.persona_fn()
                if inspect.isawaitable(result):
                    result = await result
                persona_text = result or ""
            except Exception:
                persona_text = ""
        return build_analysis_prompt(
            known, active, completed, messages, persona_text,
            max_session_rounds=self.max_session_rounds,
            max_completed_sessions=self.recent_completed_count,
        )

    async def _ask_with_retry(self, prompt: str) -> str:
        raw = await self.ask(prompt)
        if parse_analysis(raw) is None:
            raw = await self.ask(prompt)  # 解析失败重试 1 次
        return raw

    def _apply(self, sessions: list[dict], scope_id: str, now: float) -> dict:
        stats = {"sessions": 0, "memories": 0, "elements": 0, "relations": 0,
                 "impressions": 0}
        if not isinstance(sessions, list):
            sessions = []
        name_index = self._name_index(scope_id)
        for item in sessions:
            if not isinstance(item, dict):
                continue
            try:
                stats["sessions"] += 1
                session = self._apply_session(item, scope_id, now)
                normalized_status = session.status if session is not None else "ongoing"
                # 先确保要素存在并刷新索引，记忆挂接与关系解析都依赖它
                elem_map = self._ensure_elements(
                    item.get("elements") or [], scope_id, now
                )
                stats["elements"] += len(elem_map)
                name_index.update({n: e for n, (e, _role) in elem_map.items()})
                memory = self._apply_memory(
                    item, scope_id, now, normalized_status=normalized_status
                )
                if memory is not None:
                    stats["memories"] += 1
                    for name, (elem_id, role) in elem_map.items():
                        self.repo.link_memory_element(memory.id, elem_id, role)
                    for p in memory.participants:
                        if p in elem_map:
                            continue  # 已有语义角色，participant 仅作补充
                        elem_id = name_index.get(p)
                        if elem_id:
                            self.repo.link_memory_element(memory.id, elem_id, "participant")
                stats["relations"] += self._apply_relations(
                    item.get("relations") or [], scope_id, now, name_index
                )
                if self._apply_impression(item.get("impression"), scope_id, now):
                    stats["impressions"] += 1
            except Exception:
                logger.warning("处理会话失败，跳过该条会话", exc_info=True)
                continue
        return stats

    def _name_index(self, scope_id: str) -> dict[str, str]:
        """scope 内 name → element_id 索引（relations 解析用）。"""
        return {e.name: e.id for e in self.repo.list_elements(scope_id)}

    def _apply_session(self, item: dict, scope_id: str, now: float) -> Session | None:
        sid = str(item.get("session_id") or "").strip()
        existing = self.repo.get_session(sid) if sid else None
        if existing is not None and existing.scope_id != scope_id:
            existing = None  # 跨 scope 的 id 视为无效
        if existing is not None and existing.status == "completed":
            existing = None  # 已完成会话按新会话处理

        try:
            rounds = max(0, int(item.get("rounds") or 0))
        except (TypeError, ValueError):
            rounds = 0
        status = _normalize_status(
            item.get("status"), rounds, self.max_session_rounds
        )

        if existing is not None:
            existing.topic = str(item.get("topic") or existing.topic)
            existing.status = status
            existing.rounds = rounds
            existing.summary = str(item.get("summary") or existing.summary)
            existing.emotion = str(item.get("emotion") or existing.emotion)
            kws = _as_str_list(
                item.get("keywords"), split_commas=True, max_items=8
            )
            if kws:
                existing.keywords = kws
            existing.updated_at = now
            self.repo.upsert_session(existing)
            return existing

        session = Session(
            id=new_id("s"),
            scope_id=scope_id,
            topic=str(item.get("topic") or ""),
            status=status,
            rounds=rounds,
            summary=str(item.get("summary") or ""),
            keywords=_as_str_list(
                item.get("keywords"), split_commas=True, max_items=8
            ),
            emotion=str(item.get("emotion") or ""),
            created_at=now,
            updated_at=now,
        )
        self.repo.upsert_session(session)
        return session

    def _apply_memory(
        self, item: dict, scope_id: str, now: float,
        normalized_status: str | None = None,
    ) -> Memory | None:
        """只有 completed（含达到最大轮次强制完结）会话才生成记忆。"""
        if normalized_status is None:
            try:
                rounds = max(0, int(item.get("rounds") or 0))
            except (TypeError, ValueError):
                rounds = 0
            normalized_status = _normalize_status(
                item.get("status"), rounds, self.max_session_rounds
            )
        if normalized_status != "completed":
            return None
        mem_data = item.get("memory")
        if not isinstance(mem_data, dict):
            return None
        content = str(mem_data.get("content") or "").strip()
        if not content:
            return None

        participants = _as_str_list(
            mem_data.get("participants"), split_commas=True
        )
        confidence = _clamp01(mem_data.get("confidence"), DEFAULT_CONFIDENCE)
        strength = _STRENGTH_MAP.get(str(mem_data.get("strength") or ""), confidence)
        memory = Memory(
            id=new_id("mem"),
            scope_id=scope_id,
            content=content,
            details=str(mem_data.get("details") or ""),
            emotion=str(mem_data.get("emotion") or ""),
            participants=participants,
            strength=strength,
            created_at=now,
            last_accessed=now,
        )
        self.repo.upsert_memory(memory)
        return memory

    def _ensure_elements(self, raw_elements: object, scope_id: str,
                         now: float) -> dict[str, tuple[str, str]]:
        """创建/复用本会话提到的要素；返回 name → (element_id, role)。"""
        elem_map: dict[str, tuple[str, str]] = {}
        if not isinstance(raw_elements, list):
            return elem_map
        existing_categories: dict[str, str] | None = None
        for el in raw_elements:
            if not isinstance(el, dict):
                continue
            name = str(el.get("name") or "").strip()
            if not name or name in elem_map:
                continue
            category = _normalize_category(el.get("category"))
            if category is None:
                if existing_categories is None:
                    existing_categories = {
                        e.name: e.category for e in self.repo.list_elements(scope_id)
                    }
                category = existing_categories.get(name) or "trait"
                if category not in CATEGORIES:
                    category = "trait"
            elem = self.repo.get_or_create_element(scope_id, name, category, now)
            elem_map[name] = (elem.id, str(el.get("role") or ""))
        return elem_map

    def _apply_relations(self, raw_relations: object, scope_id: str, now: float,
                         name_index: dict[str, str]) -> int:
        """关系两端必须能在 scope 内解析到要素，否则丢弃（仅限已解析到的实体）。"""
        if not isinstance(raw_relations, list):
            return 0
        count = 0
        for rel in raw_relations:
            if not isinstance(rel, dict):
                continue
            src = name_index.get(str(rel.get("from") or "").strip())
            dst = name_index.get(str(rel.get("to") or "").strip())
            relation = str(rel.get("relation") or "").strip()
            if not src or not dst or src == dst or not relation:
                continue
            self.repo.upsert_connection(src, dst, relation, now)
            count += 1
        return count

    def _apply_impression(self, imp: object, scope_id: str, now: float) -> bool:
        if not isinstance(imp, dict):
            return False
        person = str(imp.get("person") or "").strip()
        if not person:
            return False
        try:
            delta = float(imp.get("score_delta") or 0.0)
        except (TypeError, ValueError):
            delta = 0.0
        delta = max(-0.5, min(0.5, delta))
        score = self.repo.adjust_impression(scope_id, person, delta, now)
        summary = str(imp.get("summary") or "").strip()
        if summary:
            self.repo.upsert_impression(scope_id, person, score, summary, now)
        # 人名同时登记为 person 要素，图谱/人物列表可见
        self.repo.get_or_create_element(scope_id, person, "person", now)
        return True