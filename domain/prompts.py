"""
提示词模板、占位符渲染、校验、JSON 契约与解析。纯函数零 IO。

默认模板与占位符渲染保持字节级兼容：整行占位符按原值插入（多行、内部空行、
反斜杠不转义），模板自身的空行才会被合并与裁剪。
"""

from __future__ import annotations

import json
import re
import time

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

_GENERATION_PLACEHOLDERS = frozenset(
    {
        "persona",
        "known_elements",
        "active_sessions",
        "completed_summaries",
        "messages",
    }
)
_INJECTION_PLACEHOLDERS = frozenset(
    {"impressions", "current_topics", "open_questions", "memories"}
)

DEFAULT_GENERATION_TEMPLATE = (
    "你是记忆整理模块。阅读下面的新消息与已知上下文，整理话题会话并产出结构化记忆。\n"
    "{persona}\n"
    "{known_elements}\n"
    "{active_sessions}\n"
    "{completed_summaries}\n"
    "{messages}"
)

DEFAULT_INJECTION_TEMPLATE = (
    "{impressions}\n"
    "\n"
    "{current_topics}\n"
    "\n"
    "{open_questions}\n"
    "\n"
    "{memories}"
)

_JSON_CONTRACT_TEMPLATE = """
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
- 会话 rounds 达到或超过 max_session_rounds（当前为 {max_session_rounds}）时必须输出 status='completed' 并提供 summary 与 memory。
- 只有 status=completed 的会话才生成 memory/summary。
- relations 只写你确认存在且值得记的关系；不要为了关联而编造。
- elements 的 category 从 person/object/place/action/trait 中选择。
"""


def _validate(
    template: str,
    allowed: frozenset[str],
    required: str | None = None,
) -> str | None:
    """按允许集合校验模板占位符；未知占位符或缺少必需占位符时返回错误串。"""
    names = _PLACEHOLDER_RE.findall(template or "")
    unknown = [name for name in dict.fromkeys(names) if name not in allowed]
    if unknown:
        return f"未知占位符：{', '.join(unknown)}"
    if required is not None and required not in names:
        return f"缺少必需占位符 {{{required}}}"
    return None


def validate_generation_template(text: str) -> str | None:
    """校验记忆生成模板：仅允许生成占位符且必须包含 {messages}；合法返回 None。"""
    return _validate(text, _GENERATION_PLACEHOLDERS, required="messages")


def validate_injection_template(text: str) -> str | None:
    """校验记忆注入模板：仅允许注入占位符；合法返回 None。"""
    return _validate(text, _INJECTION_PLACEHOLDERS)


def _render_template(template: str, values: dict[str, str]) -> str:
    """渲染模板并保留占位符值原字节。

    结构项中 None 表示模板自身的空行，字符串表示内容块（原值不重排）。
    仅清理结构空行：去掉首尾空行并合并连续空行；值内部换行原样保留。
    """
    items: list[str | None] = []
    for line in template.splitlines():
        if not line.strip():
            items.append(None)
            continue
        stripped = line.strip()
        match = _PLACEHOLDER_RE.fullmatch(stripped)
        if match is not None:
            value = values.get(match.group(1), "")
            if value:
                items.append(value)
            continue
        if _PLACEHOLDER_RE.search(line):
            replaced = _PLACEHOLDER_RE.sub(
                lambda m: values.get(m.group(1), ""), line
            )
            if replaced.strip():
                items.append(replaced)
            continue
        items.append(line.rstrip())

    while items and items[0] is None:
        items.pop(0)
    while items and items[-1] is None:
        items.pop()
    cleaned: list[str | None] = []
    for item in items:
        if item is None and cleaned and cleaned[-1] is None:
            continue
        cleaned.append(item)
    return "\n".join("" if item is None else item for item in cleaned)


def _format_known_elements(known_elements: dict[str, list[str]]) -> str:
    """按输入字典顺序格式化已知要素小节。

    与旧版输出逐字一致：即使没有任何非空类别，也保留小节标题行。
    """
    lines = ["已知要素（已存在的实体，优先复用同一名称，不要重复创建）："]
    for cat, names in known_elements.items():
        if names:
            lines.append(f"- {cat}: {', '.join(names[:40])}")
    return "\n".join(lines)


def _format_persona(persona_text: str) -> str:
    """人格设定小节；空值返回空串。"""
    if not persona_text:
        return ""
    return f"当前人格设定（用于语言风格和对“我”的行为理解）：{persona_text}"


def _format_active_sessions(active_sessions: list[dict]) -> str:
    """进行中的会话小节；空列表返回空串。"""
    if not active_sessions:
        return ""
    lines = ["进行中的会话："]
    for s in active_sessions:
        lines.append(
            f"- {s.get('id','')}: 话题「{s.get('topic','')}」（已 {s.get('rounds',0)} 轮）摘要：{s.get('summary','')}"
        )
    return "\n".join(lines)


def _format_completed_summaries(
    completed_summaries: list[str], max_completed_sessions: int
) -> str:
    """最近已完成会话摘要小节；空列表返回空串，按上限截断。"""
    if not completed_summaries:
        return ""
    lines = ["最近已完成的会话摘要："]
    # 上游按 updated_at DESC 传入（最新在前），取前缀即最近 N 条
    for s in completed_summaries[: max(0, max_completed_sessions)]:
        lines.append(f"- {s}")
    return "\n".join(lines)


def _format_messages(messages: list[dict]) -> str:
    """新消息小节（含标题与带索引行）。"""
    lines = ["新消息（带索引）："]
    for m in messages:
        lines.append(f"[{m['seq']}] {m['sender_name']}({m['sender_id']}): {m['content']}")
    return "\n".join(lines)


def _format_memories(memories: list, sender_name: str) -> str:
    """相关记忆块（【相关记忆】标题 + 带序号行）；空列表返回空串。"""
    if not memories:
        return ""
    mem_lines = ["【相关记忆】"]
    for i, cand in enumerate(memories, 1):
        mem = cand.memory if hasattr(cand, "memory") else cand
        time_str = ""
        ts = getattr(mem, "created_at", None)
        if ts:
            time_str = f"({time.strftime('%Y-%m-%d', time.localtime(ts))}) "
        content = getattr(mem, "content", "")
        participants = getattr(mem, "participants", []) or []
        if sender_name and sender_name in participants:
            mem_lines.append(f"{i}. {time_str}我记得：{content}")
        else:
            mem_lines.append(f"{i}. {time_str}{content}")
    return "\n".join(mem_lines)


def build_analysis_prompt(
    known_elements: dict[str, list[str]],
    active_sessions: list[dict],
    completed_summaries: list[str],
    messages: list[dict],
    persona_text: str,
    max_session_rounds: int = 5,
    max_completed_sessions: int = 5,
    template: str = "",
) -> str:
    """构造记忆形成 LLM 的 prompt：渲染模板并追加固定 JSON 输出契约。

    template 为空串或仅空白时使用 DEFAULT_GENERATION_TEMPLATE。
    """
    tpl = template if template and template.strip() else DEFAULT_GENERATION_TEMPLATE
    values = {
        "persona": _format_persona(persona_text),
        "known_elements": _format_known_elements(known_elements),
        "active_sessions": _format_active_sessions(active_sessions),
        "completed_summaries": _format_completed_summaries(
            completed_summaries, max_completed_sessions
        ),
        "messages": _format_messages(messages),
    }
    rendered = _render_template(tpl, values)
    contract = _JSON_CONTRACT_TEMPLATE.replace(
        "{max_session_rounds}", str(int(max_session_rounds))
    )
    return rendered + "\n" + contract


def _strip_trailing_commas_outside_strings(text: str) -> str:
    """删除 JSON 字符串字面量之外的尾逗号（`,}` / `,]`），不触碰字符串内容。"""
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def parse_analysis(raw: str) -> dict | None:
    """宽松解析 LLM 输出的 JSON（容忍前后缀/尾逗号），失败返回 None。"""
    if not raw:
        return None
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    for attempt in (candidate, _strip_trailing_commas_outside_strings(candidate)):
        try:
            data = json.loads(attempt)
        except (TypeError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("sessions"), list):
            return data
    return None


def build_injection_text(
    memories: list,
    impressions_summary: str,
    active_topics: str,
    open_questions: str,
    sender_name: str,
    template: str = "",
) -> str:
    """拼装注入文本：按模板渲染【人物印象】/【当前话题】/【待回应】/【相关记忆】块。

    template 为空串或仅空白时使用 DEFAULT_INJECTION_TEMPLATE。
    """
    tpl = template if template and template.strip() else DEFAULT_INJECTION_TEMPLATE
    values = {
        "impressions": impressions_summary or "",
        "current_topics": f"【当前话题】{active_topics}" if active_topics else "",
        "open_questions": f"【待回应】{open_questions}" if open_questions else "",
        "memories": _format_memories(memories, sender_name),
    }
    return _render_template(tpl, values)


__all__ = [
    "DEFAULT_GENERATION_TEMPLATE",
    "DEFAULT_INJECTION_TEMPLATE",
    "build_analysis_prompt",
    "build_injection_text",
    "parse_analysis",
    "validate_generation_template",
    "validate_injection_template",
]
