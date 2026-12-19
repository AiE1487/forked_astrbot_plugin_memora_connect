"""
domain.prompts 单元测试：占位符渲染、值字节保持、模板校验与默认模板字面量。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(["domain.models", "domain.prompts"])
models = mods["memora.domain.models"]
prompts = mods["memora.domain.prompts"]

NOW = 1_700_000_000.0
_PERSONA_PREFIX = "当前人格设定（用于语言风格和对“我”的行为理解）："
_MESSAGES = [
    {"seq": 1, "sender_name": "张三", "sender_id": "u1", "content": "测试消息"}
]
_GEN_TEMPLATE = (
    "头部\n{persona}\n{known_elements}\n{active_sessions}\n"
    "{completed_summaries}\n{messages}\n尾部"
)


def _mem(mid, content, **kw):
    defaults = {"scope_id": "g1", "created_at": NOW, "last_accessed": NOW}
    defaults.update(kw)
    return models.Memory(id=mid, content=content, **defaults)


def _gen_body(prompt):
    """截取渲染主体（不含固定 JSON 契约）。"""
    return prompt.split("\n\n输出：仅输出", 1)[0]


class TestGenerationPlaceholders:
    def test_persona_section(self):
        body = _gen_body(
            prompts.build_analysis_prompt(
                {}, [], [], _MESSAGES, "傲娇猫娘", template=_GEN_TEMPLATE
            )
        )
        assert body == (
            "头部\n"
            "当前人格设定（用于语言风格和对“我”的行为理解）：傲娇猫娘\n"
            "已知要素（已存在的实体，优先复用同一名称，不要重复创建）：\n"
            "新消息（带索引）：\n"
            "[1] 张三(u1): 测试消息\n"
            "尾部"
        )

    def test_known_elements_section(self):
        body = _gen_body(
            prompts.build_analysis_prompt(
                {"person": ["张三"]}, [], [], _MESSAGES, "", template=_GEN_TEMPLATE
            )
        )
        assert body == (
            "头部\n"
            "已知要素（已存在的实体，优先复用同一名称，不要重复创建）：\n"
            "- person: 张三\n"
            "新消息（带索引）：\n"
            "[1] 张三(u1): 测试消息\n"
            "尾部"
        )

    def test_active_sessions_section(self):
        sessions = [{"id": "s1", "topic": "旅行", "rounds": 2, "summary": "计划中"}]
        body = _gen_body(
            prompts.build_analysis_prompt(
                {}, sessions, [], _MESSAGES, "", template=_GEN_TEMPLATE
            )
        )
        assert body == (
            "头部\n"
            "已知要素（已存在的实体，优先复用同一名称，不要重复创建）：\n"
            "进行中的会话：\n"
            "- s1: 话题「旅行」（已 2 轮）摘要：计划中\n"
            "新消息（带索引）：\n"
            "[1] 张三(u1): 测试消息\n"
            "尾部"
        )

    def test_completed_summaries_section(self):
        body = _gen_body(
            prompts.build_analysis_prompt(
                {}, [], ["上周聊了工作"], _MESSAGES, "", template=_GEN_TEMPLATE
            )
        )
        assert body == (
            "头部\n"
            "已知要素（已存在的实体，优先复用同一名称，不要重复创建）：\n"
            "最近已完成的会话摘要：\n"
            "- 上周聊了工作\n"
            "新消息（带索引）：\n"
            "[1] 张三(u1): 测试消息\n"
            "尾部"
        )

    def test_empty_sections_disappear_except_known_elements_heading(self):
        body = _gen_body(
            prompts.build_analysis_prompt(
                {}, [], [], _MESSAGES, "", template=_GEN_TEMPLATE
            )
        )
        assert body == (
            "头部\n"
            "已知要素（已存在的实体，优先复用同一名称，不要重复创建）：\n"
            "新消息（带索引）：\n"
            "[1] 张三(u1): 测试消息\n"
            "尾部"
        )
        for heading in (
            "进行中的会话：",
            "最近已完成的会话摘要：",
            "当前人格设定",
        ):
            assert heading not in body

    def test_known_elements_heading_present_when_empty(self):
        # 与旧版逐字兼容：空 dict 或全部类别为空列表时仍输出固定小节标题
        heading = "已知要素（已存在的实体，优先复用同一名称，不要重复创建）："
        for empty in ({}, {"person": [], "place": []}):
            body = _gen_body(
                prompts.build_analysis_prompt(
                    empty, [], [], _MESSAGES, "", template=_GEN_TEMPLATE
                )
            )
            assert body.splitlines()[1] == heading

    def test_known_elements_preserves_dict_order(self):
        prompt = prompts.build_analysis_prompt(
            {"place": ["公园"], "person": ["张三"]},
            [],
            [],
            _MESSAGES,
            "",
            template=_GEN_TEMPLATE,
        )
        assert prompt.index("- place: 公园") < prompt.index("- person: 张三")


class TestInjectionPlaceholders:
    def test_impressions_block(self):
        text = prompts.build_injection_text(
            [], "【人物印象】\n小明: 靠谱", "", "", "",
            template="{impressions}",
        )
        assert text == "【人物印象】\n小明: 靠谱"
        assert prompts.build_injection_text(
            [], "", "", "", "", template="{impressions}"
        ) == ""

    def test_current_topics_block(self):
        assert prompts.build_injection_text(
            [], "", "周末计划", "", "", template="{current_topics}"
        ) == "【当前话题】周末计划"
        assert prompts.build_injection_text(
            [], "", "", "", "", template="{current_topics}"
        ) == ""

    def test_open_questions_block(self):
        assert prompts.build_injection_text(
            [], "", "", "周末去哪？", "", template="{open_questions}"
        ) == "【待回应】周末去哪？"
        assert prompts.build_injection_text(
            [], "", "", "", "", template="{open_questions}"
        ) == ""

    def test_memories_block(self):
        date = time.strftime("%Y-%m-%d", time.localtime(NOW))
        mem = _mem("m1", "一起吃火锅", participants=["张三"])
        text = prompts.build_injection_text(
            [mem], "", "", "", "张三", template="{memories}"
        )
        assert text == f"【相关记忆】\n1. ({date}) 我记得：一起吃火锅"
        assert prompts.build_injection_text(
            [], "", "", "", "", template="{memories}"
        ) == ""

    def test_absent_placeholder_omits_block(self):
        date = time.strftime("%Y-%m-%d", time.localtime(NOW))
        mem = _mem("m1", "一起吃火锅")
        text = prompts.build_injection_text(
            [mem],
            "【人物印象】\n小明: 靠谱",
            "周末计划",
            "周末去哪？",
            "张三",
            template="{current_topics}\n\n{open_questions}",
        )
        assert text == "【当前话题】周末计划\n\n【待回应】周末去哪？"
        assert "【人物印象】" not in text
        assert "【相关记忆】" not in text
        assert date not in text

    def test_default_template_all_empty(self):
        assert prompts.build_injection_text([], "", "", "", "") == ""


class TestTemplateBlankLines:
    def test_empty_placeholder_line_removed(self):
        text = prompts.build_injection_text(
            [], "", "", "", "", template="A\n{impressions}\n{memories}\nB"
        )
        assert text == "A\nB"

    def test_multiple_blank_lines_collapsed(self):
        assert prompts.build_injection_text(
            [], "", "", "", "", template="A\n\n\n\nB"
        ) == "A\n\nB"

    def test_leading_and_trailing_blank_lines_removed(self):
        assert prompts.build_injection_text(
            [], "", "", "", "", template="\n\nA\nB\n\n"
        ) == "A\nB"

    def test_blank_lines_around_empty_placeholder_collapse(self):
        assert prompts.build_injection_text(
            [], "", "", "", "", template="A\n\n{impressions}\n\nB"
        ) == "A\n\nB"

    def test_mixed_line_keeps_user_text(self):
        assert prompts.build_injection_text(
            [], "IP", "", "", "", template="前缀 {impressions} 后缀"
        ) == "前缀 IP 后缀"

    def test_mixed_line_removed_when_replacement_blank(self):
        assert prompts.build_injection_text(
            [], "", "", "", "", template="A\n{impressions} {memories}\nB"
        ) == "A\nB"


class TestValueBytes:
    def test_generation_full_line_preserves_bytes_and_trailing_newline(self):
        persona = "第一行\n\n含反斜杠 C:\\new 与 \\1\n末行\n"
        content = "路径 D:\\temp\n\n第二段\n"
        messages = [
            {"seq": 1, "sender_name": "甲", "sender_id": "u1", "content": content}
        ]
        prompt = prompts.build_analysis_prompt(
            {}, [], [], messages, persona, template="开头\n{persona}\n{messages}"
        )
        expected_rendered = (
            "开头\n"
            + _PERSONA_PREFIX
            + r"""第一行

含反斜杠 C:\new 与 \1
末行

新消息（带索引）：
[1] 甲(u1): 路径 D:\temp

第二段
"""
        )
        assert prompt.startswith(expected_rendered + "\n\n输出：仅输出")

    def test_generation_mixed_line_preserves_bytes(self):
        persona = r"""A\1\g<0>
第二行"""
        content = "路径 D:\\temp\n\n第二段\\1"
        messages = [
            {"seq": 1, "sender_name": "甲", "sender_id": "u1", "content": content}
        ]
        prompt = prompts.build_analysis_prompt(
            {},
            [],
            [],
            messages,
            persona,
            template="前 {persona} 后\n中 {messages} 尾",
        )
        expected_rendered = (
            "前 " + _PERSONA_PREFIX + persona + " 后\n"
            "中 新消息（带索引）：\n"
            "[1] 甲(u1): " + content + " 尾"
        )
        assert prompt.startswith(expected_rendered + "\n\n输出：仅输出")

    def test_injection_preserves_bytes_full_line_and_mixed(self):
        mem = _mem("m1", "路径 C:\\new\n\n第二段\\1", participants=["张三"])
        date = time.strftime("%Y-%m-%d", time.localtime(NOW))
        expected_block = rf"""【相关记忆】
1. ({date}) 我记得：路径 C:\new

第二段\1"""
        assert prompts.build_injection_text(
            [mem], "", "", "", "张三"
        ) == expected_block
        assert prompts.build_injection_text(
            [mem], "", "", "", "张三",
            template=prompts.DEFAULT_INJECTION_TEMPLATE,
        ) == expected_block
        mixed = prompts.build_injection_text(
            [mem], "", "", "", "张三", template="前 {memories} 后"
        )
        assert mixed == "前 " + expected_block + " 后"

    def test_injection_impressions_mixed_preserves_backslashes(self):
        impression = "【人物印象】\n甲: C:\\new\n\n第二行\\1"
        text = prompts.build_injection_text(
            [], impression, "", "", "", template="印象：{impressions}"
        )
        assert text == "印象：" + impression


class TestBracesSafety:
    def test_json_snippet_preserved(self):
        template = '说明：{"sessions": []}\n{messages}'
        assert prompts.validate_generation_template(template) is None
        prompt = prompts.build_analysis_prompt(
            {}, [], [], _MESSAGES, "", template=template
        )
        assert '说明：{"sessions": []}' in prompt
        assert "[1] 张三(u1): 测试消息" in prompt
        assert prompts.build_injection_text(
            [], "", "", "", "", template='{"sessions": []}'
        ) == '{"sessions": []}'

    def test_chinese_braces_not_placeholder(self):
        template = "{中文}\n{messages}"
        assert prompts.validate_generation_template(template) is None
        prompt = prompts.build_analysis_prompt(
            {}, [], [], _MESSAGES, "", template=template
        )
        assert "{中文}" in prompt


class TestValidation:
    def test_generation_missing_messages(self):
        err = prompts.validate_generation_template("只有文本\n{persona}")
        assert err is not None
        assert "缺少必需占位符 {messages}" in err

    def test_generation_unknown_placeholder(self):
        err = prompts.validate_generation_template("{messages}\n{unknown}")
        assert err is not None
        assert "未知占位符" in err and "unknown" in err

    def test_generation_valid(self):
        assert prompts.validate_generation_template(
            "头\n{messages}\n尾"
        ) is None

    def test_injection_unknown_placeholder(self):
        err = prompts.validate_injection_template("{memories}\n{bad}")
        assert err is not None
        assert "未知占位符" in err and "bad" in err

    def test_injection_plain_text_valid(self):
        assert prompts.validate_injection_template("纯文本没有占位符") is None
        assert prompts.validate_injection_template("{memories}") is None


class TestDefaultTemplates:
    def test_default_generation_full_matches_snapshot(self):
        kwargs = {
            "known_elements": {"person": ["张三"], "place": ["火锅店"]},
            "active_sessions": [
                {"id": "s1", "topic": "旅行", "rounds": 2, "summary": "计划中"}
            ],
            "completed_summaries": ["上周聊了工作"],
            "messages": [
                {"seq": 1, "sender_name": "张三", "sender_id": "u1",
                 "content": "周末去爬山"},
                {"seq": 2, "sender_name": "李四", "sender_id": "u2",
                 "content": "好呀"},
            ],
            "persona_text": "傲娇猫娘",
            "max_session_rounds": 5,
            "max_completed_sessions": 5,
        }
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
        default_prompt = prompts.build_analysis_prompt(**kwargs, template="")
        explicit_prompt = prompts.build_analysis_prompt(
            **kwargs, template=prompts.DEFAULT_GENERATION_TEMPLATE
        )
        whitespace_prompt = prompts.build_analysis_prompt(
            **kwargs, template="  \n\t"
        )
        assert default_prompt == expected
        assert explicit_prompt == expected
        assert whitespace_prompt == expected

    def test_default_generation_multiline_matches_snapshot(self):
        kwargs = {
            "known_elements": {},
            "active_sessions": [],
            "completed_summaries": [],
            "messages": [
                {
                    "seq": 1,
                    "sender_name": "甲",
                    "sender_id": "u1",
                    "content": "路径 D:\\temp\n\n第二段",
                }
            ],
            "persona_text": "第一行\n\n含反斜杠 C:\\new 与 \\1\n末行",
            "max_session_rounds": 5,
        }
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
        assert prompts.build_analysis_prompt(**kwargs, template="") == expected
        assert prompts.build_analysis_prompt(
            **kwargs, template=prompts.DEFAULT_GENERATION_TEMPLATE
        ) == expected

    def test_default_generation_known_order_both_directions(self):
        place_first = prompts.build_analysis_prompt(
            {"place": ["公园"], "person": ["张三"]},
            [], [], _MESSAGES, "", template="",
        )
        person_first = prompts.build_analysis_prompt(
            {"person": ["张三"], "place": ["公园"]},
            [], [], _MESSAGES, "", template="",
        )
        assert place_first == prompts.build_analysis_prompt(
            {"place": ["公园"], "person": ["张三"]},
            [], [], _MESSAGES, "",
            template=prompts.DEFAULT_GENERATION_TEMPLATE,
        )
        assert person_first == prompts.build_analysis_prompt(
            {"person": ["张三"], "place": ["公园"]},
            [], [], _MESSAGES, "",
            template=prompts.DEFAULT_GENERATION_TEMPLATE,
        )
        assert place_first.index("- place: 公园") < place_first.index(
            "- person: 张三"
        )
        assert person_first.index("- person: 张三") < person_first.index(
            "- place: 公园"
        )

    def test_default_injection_full_and_empty(self):
        date = time.strftime("%Y-%m-%d", time.localtime(NOW))
        mem = _mem("m1", "一起吃火锅", participants=["张三"])
        impression = "【人物印象】\n小明: 话痨但靠谱 (好感度: 很高)"
        expected = (
            impression + "\n\n"
            "【当前话题】周末计划\n\n"
            "【待回应】周末去哪？\n\n"
            f"【相关记忆】\n1. ({date}) 我记得：一起吃火锅"
        )
        assert prompts.build_injection_text(
            [mem], impression, "周末计划", "周末去哪？", "张三"
        ) == expected
        assert prompts.build_injection_text(
            [mem], impression, "周末计划", "周末去哪？", "张三",
            template=prompts.DEFAULT_INJECTION_TEMPLATE,
        ) == expected
        assert prompts.build_injection_text([], "", "", "", "") == ""
        assert prompts.build_injection_text(
            [], "", "", "", "", template=prompts.DEFAULT_INJECTION_TEMPLATE
        ) == ""

    def test_default_injection_backslash_memory(self):
        date = time.strftime("%Y-%m-%d", time.localtime(NOW))
        mem = _mem("m1", "路径 C:\\new\n\n第二段\\1", participants=["张三"])
        expected = rf"""【相关记忆】
1. ({date}) 我记得：路径 C:\new

第二段\1"""
        assert prompts.build_injection_text(
            [mem], "", "", "", "张三"
        ) == expected
        assert prompts.build_injection_text(
            [mem], "", "", "", "张三",
            template=prompts.DEFAULT_INJECTION_TEMPLATE,
        ) == expected
