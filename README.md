# AstrBot Memora Connect

<div align="center">

![Version](https://img.shields.io/badge/version-v0.7.0-green?style=for-the-badge) ![Author](https://img.shields.io/badge/author-aie1487-blue?style=for-the-badge) ![AstrBot](https://img.shields.io/badge/AstrBot-plugin-blue?style=for-the-badge)

**给 AstrBot 机器人的类人记忆与印象系统 — 自动记住对话里值得记住的事**

</div>

---

## 简介

Memora Connect 让 AstrBot 机器人拥有跨对话的持久记忆。插件在聊天过程中自动收集消息，攒够一批或对话空闲时交给整理模型分析，把值得长期记住的内容整理成记忆，同时抽出人物、地点等要素、要素之间的关系，以及对每个人的印象和好感度，全部写入一个 SQLite 库。之后每次请求模型之前，按相关度召回记忆并注入上下文，机器人就能接着之前聊过的话题继续。

```
聊天消息 → 缓冲 → 攒满阈值或空闲时触发 → 一次调用整理模型 → 记忆 / 要素 / 关系 / 印象落库
                                                                            ↓
用户请求 → 关键词 + 图联想两路召回、融合排序 → 【人物印象】【当前话题】【待回应】【相关记忆】注入上下文
```

## 功能特性

| | |
|---|---|
| 🧠 自动记忆形成 | 攒满 `topic_message_threshold` 条消息，或对话空闲 `formation_idle_flush_seconds` 秒后，一次调用整理模型批量分析，产出记忆、要素、关系和印象 |
| 💬 话题追踪 | 把连续的聊天整理成话题会话；进行中的话题和待回应的问题会随记忆一起注入，帮助机器人接上话头 |
| 🔍 相关度召回 | 关键词（SQLite FTS5 trigram，宿主不支持时自动降级为 LIKE）与图联想（提到某个人物时带出相关的记忆）两路召回，按权重融合，达到阈值才注入 |
| 🌐 知识图谱 | 人物、地点、物品等要素作为节点，整理模型提取的关系作为边；可在管理页面浏览，也可用指令生成图片 |
| 👤 印象系统 | 每个人独立的好感度和印象摘要，与记忆强度分开维护 |
| 👥 记忆空间隔离 | 默认每个群、每个私聊各有一份记忆；也可以关闭隔离，全部共用一份 |
| ⚙️ 模型下拉选择 | 整理记忆用的对话模型和嵌入模型都在 WebUI 配置页里下拉选择 |
| ✏️ 提示词可改 | 记忆生成提示词和注入提示词都能用模板自定义 |
| 🖥️ 管理页面 | 在 WebUI 里查看、搜索、增删改记忆、概念和印象，浏览知识图谱 |

## 环境要求

- **AstrBot**：建议 v4.30.4 及以上（本插件按 v4.30.5 核对）。更低的版本没有测试过；嵌入模型的下拉框在 v4.30.4 之前的 WebUI 里会显示成普通输入框。
- **依赖**：没有额外的必装依赖。`/记忆 图谱` 生成图片需要可选的 `matplotlib` 和 `networkx`，没装时指令会给出提示。

## 安装

1. **从 GitHub 安装**：WebUI → 插件管理 → 安装插件，仓库地址填 `https://github.com/AiE1487/forked_astrbot_plugin_memora_connect`。
2. **手动安装**：把仓库下载并解压到 AstrBot 的 `data/plugins/` 目录，然后在插件管理页重载。
3. 安装后打开插件配置页，在「整理记忆用 LLM」里选一个对话模型（留空则使用当前默认对话模型），保存。
4. 直接开始聊天即可。发送 `/记忆 状态` 可以查看当前记忆空间的统计。

## 指令

| 命令 | 作用 |
|---|---|
| `/记忆 回忆 [关键词]` | 按关键词召回相关记忆；不带关键词时列出最近 10 条，并附带完整 ID |
| `/记忆 删除 <记忆ID>` | 删除当前记忆空间里的一条记忆，ID 从 `/记忆 回忆` 的结果里复制 |
| `/记忆 状态` | 查看当前记忆空间的记忆、要素、关系、印象、话题数量 |
| `/记忆 印象 <人名>` | 查询对某人的印象、好感度和相关记忆 |
| `/记忆 图谱 [布局]` | 生成知识图谱图片，布局可选 `auto`、`force_directed`、`circular`、`kamada_kawai`、`spectral`、`community`、`hierarchical` |

## 模型可调用的工具

机器人对话时，模型可以自动调用下面五个工具，不需要用户发指令：

| 工具 | 作用 |
|---|---|
| `create_memory` | 主动创建一条记忆，可以带上要素、参与者、情绪等 |
| `recall_memory` | 按关键词召回相关记忆 |
| `delete_memory` | 删除指定 ID 的记忆 |
| `adjust_impression` | 调整对某人的好感度（可正可负），并记录原因 |
| `record_impression` | 记录或更新对某人的印象摘要 |

## 记忆管理页面

安装后，WebUI 的「扩展功能」里会出现 Memora Connect 页面：

- **概念 / 记忆 / 印象**三个标签页，可以查看、新建、编辑、删除；
- **知识图谱**视图，点节点查看这个要素下的记忆，右键可以新建概念、建立连接；
- 顶部的**全局搜索**，以及按记忆空间（群聊、私聊）切换。

## 配置项

全部配置都在 WebUI 的插件配置页里修改，保存后插件会自动重载。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `enable_group_isolation` | `true` | 群聊/私聊隔离。开启后每个群、每个私聊各有独立的记忆空间；关闭则全部共用一个 |
| `group_chat_memory_mode` | `at_only` | 群聊消息收集范围。`at_only` 只有 @机器人 的群消息进入记忆；`all` 是群聊全部消息 |
| `enable_persona_injection_in_memory_generation` | `true` | 整理记忆时让模型知道当前的人格设定，以便正确理解「我」是谁 |
| `enable_embedding_recall` | `false` | 语义召回开关。目前语义召回还没有生效，见「已知限制」 |
| `recall_weight_keyword` | `0.2` | 召回权重：关键词 |
| `recall_weight_semantic` | `0.6` | 召回权重：语义 |
| `recall_weight_graph` | `0.2` | 召回权重：图谱。提到相关人物、地点时顺带召回关联的记忆，置 0 关闭联想 |
| `memory_injection_threshold` | `0.3` | 注入阀门（0~1）。记忆达到这个相关度才会注入，调高则注入更少 |
| `max_injected_memories` | `5` | 单次对话最多注入多少条记忆 |
| `recency_half_life_hours` | `72` | 记忆的时间衰减半衰期，单位小时，越大旧记忆越不容易被淡化 |
| `topic_message_threshold` | `20` | 累计这么多条消息后，让模型整理一次这批消息的记忆 |
| `formation_idle_flush_seconds` | `60` | 对话沉默这么多秒后，让模型整理一次未收尾的话题记忆 |
| `max_session_rounds` | `5` | 同一个话题超过这个轮次后强制完结并生成记忆 |
| `recent_completed_sessions_count` | `5` | 整理时附带最近完结话题的摘要，帮助话题延续 |
| `conversation_history_count` | `24` | 单次整理最多送多少条消息给模型 |
| `memory_generation_prompt` | 空 | 记忆生成提示词，见「提示词自定义」 |
| `memory_injection_prompt` | 空 | 记忆注入提示词，见「提示词自定义」 |
| `llm_provider` | 空 | 整理记忆用的对话模型，下拉选择。留空使用当前默认对话模型 |
| `embedding_provider` | 空 | 语义召回用的嵌入模型，下拉选择。留空使用第一个已启用的嵌入提供商，没有则跳过语义召回 |
| `exclude_keywords` | `[]` | 排除关键词，命中这些词的消息不会进入记忆 |

三个召回权重按比例自动归一化，只有当次召回里有命中的那几路参与分配。

## 提示词自定义

两个提示词配置都是模板：留空（或只写空白）时使用内置默认模板，这样以后升级改进默认提示词时，不会覆盖你改过的内容。模板里用 `{占位符}` 的位置会由插件填入内容。

### 记忆生成提示词（`memory_generation_prompt`）

控制送给整理模型的模板主体，支持以下占位符：

| 占位符 | 说明 |
|---|---|
| `{persona}` | 当前人格设定 |
| `{known_elements}` | 已知要素（已经存在的实体） |
| `{active_sessions}` | 进行中的会话 |
| `{completed_summaries}` | 最近已完成的会话摘要 |
| `{messages}` | 新消息，**必填** |

模板末尾由插件固定追加 JSON 输出格式和规则（包括话题轮次达到 `max_session_rounds` 时必须标记完结、`status` 的取值、`category` 的取值等），这部分不可修改，否则插件无法解析模型的输出。

### 记忆注入提示词（`memory_injection_prompt`）

控制注入对话模型的文本结构，支持以下占位符：

| 占位符 | 说明 |
|---|---|
| `{impressions}` | 人物印象 |
| `{current_topics}` | 当前话题 |
| `{open_questions}` | 待回应 |
| `{memories}` | 相关记忆 |

可以调整块的顺序、加说明文字，或者删掉某个占位符来停用对应的块。`【人物印象】`、`【当前话题】`、`【待回应】`、`【相关记忆】` 这四个标记由插件生成，不可自定义。

### 渲染规则

- 每个占位符展开为一个完整的小节或块，带着插件生成的标题。`{persona}`、`{active_sessions}`、`{completed_summaries}` 和四个注入占位符在没有内容时整块消失；`{known_elements}` 和 `{messages}` 没有内容时也保留标题行。
- 一行里只有占位符时，值为空就整行删除；一行里文字和占位符混写时，替换后整行为空才删除，否则保留你写的文字。
- 模板里连续的空行会合并成一个，首尾的空行会被去掉。
- 占位符的内容原样插入，多行、内部空行和反斜杠不会被改写或转义。

生成模板缺少 `{messages}`，或者任一模板里有未知占位符时，插件启动会记录告警并回退到默认模板。

默认生成模板全文：

```text
你是记忆整理模块。阅读下面的新消息与已知上下文，整理话题会话并产出结构化记忆。
{persona}
{known_elements}
{active_sessions}
{completed_summaries}
{messages}
```

默认注入模板全文：

```text
{impressions}

{current_topics}

{open_questions}

{memories}
```

## 从原版迁移

本插件由 qa296 的 [astrbot_plugin_memora_connect](https://github.com/qa296/astrbot_plugin_memora_connect) 修改而来。插件标识没有变（仍是 `astrbot_plugin_memora_connect`），所以：

- **记忆库直接沿用。** 数据在 `data/plugin_data/astrbot_plugin_memora_connect/memora_connect/memora.db`。停用原版、装上本插件即可，两个不要同时启用。如果这个目录里还有更早的 v1 结构数据库，启动时会自动迁移，迁移前会留一份 `*.v1_backup` 备份。
- **配置有这些变化：**
  - 总开关 `enable_memory_system` 已移除。旧配置里残留的 `false` 会被忽略，插件始终工作；想停用请在插件管理页停用或卸载插件。
  - `llm_provider` / `embedding_provider` 改为下拉选择，保存的是提供商实例 ID。旧配置里手填的值（旧版默认值 `openai`、提供商源 ID、适配器 type/provider、模型名或提供商名称）会按提供商配置里能读到的字段兼容匹配；匹配不到时，`llm_provider` 记录告警并回退到默认对话模型，`embedding_provider` 记录告警并跳过语义召回。
  - 新增 `memory_generation_prompt` 和 `memory_injection_prompt` 两个提示词配置，留空就是原来的行为。
  - 删除了从未生效的 `open_topic_retention_days`。
- **关闭群聊隔离时的行为变了。** 现在关闭 `enable_group_isolation` 后，群聊和私聊统一使用 `default` 空间。旧版关闭隔离时群聊仍按群号写入各自的记忆空间，这部分旧数据不会自动合并，也不会被删除；插件启动时检测到会在日志里给出告警。想继续访问旧的群记忆，可以恢复 `enable_group_isolation=true`，或者备份后手动把旧记忆空间的 `scope_id` 改成 `default`。

## 已知限制

- **语义召回还没有生效。** `enable_embedding_recall`、`embedding_provider` 和语义权重都已经就绪，但当前版本不会为记忆计算并保存向量，所以打开后也不会产生语义召回的结果。关键词和图联想两路召回不受影响。
- **图联想带出的「邻居」记忆在默认阈值下经常达不到注入线。** 查询提到某个人物时，直接挂在这个人物身上的记忆可以召回；只是通过关系连到他的其他要素的记忆，得分上限比较低。需要时可以调低 `memory_injection_threshold`。

## 项目结构

```
main.py                  插件入口：事件处理、/记忆 指令、LLM 工具、对外 *_api 方法、装配
astrbot_adapter.py       AstrBot 宿主适配：查找提供商、调用对话模型、取向量、读人格
application/             应用层
  formation.py           记忆形成：组装提示词 → 调用模型 → 解析 → 落库
  ingest.py              消息入站与触发时机
  recall.py              召回：关键词与图联想，融合排序，拼装注入文本
  visualization.py       知识图谱的数据与图片渲染
domain/                  领域层，不依赖 AstrBot
  models.py              数据模型
  scoring.py             检索与打分
  prompts.py             提示词模板、占位符渲染、校验与输出解析
storage/                 存储层
  schema.py              表结构与索引
  repository.py          SQLite 仓储
  migrate_v1.py          v1 结构数据库迁移
web/api.py               管理页面的后端接口
pages/memora-connect/    管理页面（index.html、app.js、style.css）
tests/                   pytest 测试
_conf_schema.json        配置项定义
```

## 开发与测试

```
python -m pytest -q
ruff check .
```

测试用 `tests/conftest.py` 里的桩替代 `astrbot`，不需要真实宿主就能运行；`@filter` 处理器之外的新测试请沿用这套桩，不要各自再写一份。

## 来源与致谢

本项目基于 [qa296/astrbot_plugin_memora_connect](https://github.com/qa296/astrbot_plugin_memora_connect) 修改而来，感谢原作者。在此基础上做了提供商下拉选择、提示词可配置、移除总开关，以及一批缺陷修复和模块整理。

## 问题反馈

[GitHub Issues](https://github.com/AiE1487/forked_astrbot_plugin_memora_connect/issues)
