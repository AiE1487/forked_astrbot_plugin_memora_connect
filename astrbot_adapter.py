"""
AstrBot 宿主适配：提供商解析（含旧配置值兼容）、LLM 调用、嵌入向量与人格读取，与业务管线解耦。

主插件把 AstrBot context/config 注入本适配器，业务管线只消费回调与向量结果。
"""

from __future__ import annotations

import inspect

from astrbot.api import logger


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


class AstrBotAdapter:
    """AstrBot 宿主能力适配器：持有原 config 对象，配置读取保留 .get 默认值语义。"""

    def __init__(self, context, config):
        self.context = context
        self.cfg = config

    def _configured_provider(self, raw: str, candidates_getter, is_valid):
        """按配置值解析提供商：先按 ID 精确查，再按旧值别名匹配；均失败返回 None。"""
        get_by_id = getattr(self.context, "get_provider_by_id", None)
        provider = get_by_id(raw) if callable(get_by_id) else None
        if is_valid(provider):
            return provider
        get_all = getattr(self.context, candidates_getter, None)
        candidates = list(get_all() or []) if callable(get_all) else []
        provider = _find_legacy_provider(raw, candidates)
        if is_valid(provider):
            return provider
        return None

    async def resolve_chat_provider(self, umo=None):
        """解析对话提供商：配置值优先，失败告警并回退默认对话模型。"""
        raw = str(self.cfg.get("llm_provider", "") or "").strip()
        if raw:
            provider = self._configured_provider(
                raw, "get_all_providers", _is_chat_provider
            )
            if provider is not None:
                return provider
            logger.warning(
                f"llm_provider={raw!r} 找不到可用对话模型，回退默认对话模型"
            )
        get_async = getattr(self.context, "get_using_provider_async", None)
        if callable(get_async):
            return await get_async(umo=umo)
        return self.context.get_using_provider(umo)

    def resolve_embedding_provider(self):
        """解析嵌入提供商：留空取首个；配置失败告警并返回 None，跳过语义召回。"""
        raw = str(self.cfg.get("embedding_provider", "") or "").strip()
        get_all = getattr(self.context, "get_all_embedding_providers", None)
        if raw:
            provider = self._configured_provider(
                raw, "get_all_embedding_providers", _is_embedding_provider
            )
            if provider is not None:
                return provider
            logger.warning(
                f"embedding_provider={raw!r} 找不到可用嵌入模型，跳过语义召回"
            )
            return None
        candidates = list(get_all() or []) if callable(get_all) else []
        return candidates[0] if candidates else None

    async def ask_llm(self, prompt: str) -> str:
        """调用对话提供商返回 completion_text；无可用提供商时抛 RuntimeError。"""
        provider = await self.resolve_chat_provider()
        if provider is None:
            raise RuntimeError("无可用 LLM 提供商（检查 llm_provider 配置）")
        response = await provider.text_chat(prompt=prompt, contexts=[])
        return getattr(response, "completion_text", "") or ""

    async def get_embedding(self, text: str) -> list[float]:
        """获取文本嵌入向量；提供商不可用或返回非法时告警并返回空列表。"""
        provider = self.resolve_embedding_provider()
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

    async def persona_text(self) -> str:
        """读取默认人格提示词；开关关闭、无管理器或读取失败时返回空串。"""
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


__all__ = ["AstrBotAdapter"]
