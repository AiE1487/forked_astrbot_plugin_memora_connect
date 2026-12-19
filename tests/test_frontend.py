"""
前端 app.js 回归测试：用 Node vm + 最小 document/window stub 加载页面脚本，
覆盖概念面板记忆 emotion、印象详情 summary 为空、图谱节点名称/标签与连接面板提示。
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "pages" / "memora-connect" / "app.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="需要 Node.js 运行前端回归测试")


JS_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');

const appPath = process.env.MEMORA_APP_JS;
const code = fs.readFileSync(appPath, 'utf8');

function makeEl(id) {
  return {
    id,
    style: {},
    innerHTML: '',
    textContent: '',
    value: '',
    className: '',
    dataset: {},
    classList: { add() {}, remove() {}, contains() { return false; } },
    appendChild() {},
    addEventListener() {},
    focus() {},
    closest() { return null; },
  };
}

const elements = {};
function getEl(id) {
  if (!elements[id]) elements[id] = makeEl(id);
  return elements[id];
}

const document = {
  getElementById: (id) => getEl(id),
  querySelectorAll: () => [],
  querySelector: () => makeEl('query'),
  createElement: (tag) => makeEl(tag),
  addEventListener: () => {},
};

const bridge = {
  getImpl: async () => ({}),
  postImpl: async () => ({}),
};
const window = {
  AstrBotPluginPage: {
    apiGet: (endpoint, params) => bridge.getImpl(endpoint, params || {}),
    apiPost: (endpoint, body) => bridge.postImpl(endpoint, body || {}),
    ready: async () => {},
  },
};

const context = vm.createContext({
  window,
  document,
  console: { log() {}, error() {}, warn() {} },
  setTimeout,
  clearTimeout,
  confirm: () => true,
});

vm.runInContext(code, context, { filename: appPath });

const UI = window.UI;
const App = window.App;
const Graph = window.Graph;

function decodeHtml(value) {
  return String(value)
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&');
}

async function main() {
  const results = {};

  // --- 场景 1：概念面板记忆卡片带 emotion，并可原样提交 ---
  let panelCapture = null;
  UI.showPanel = (title, content, footer) => {
    panelCapture = { title, content, footer };
  };
  bridge.getImpl = async (endpoint, params) => {
    if (endpoint === 'memories' && params.element_id) {
      return {
        memories: [
          {
            id: 'm1',
            content: '和小明吃饭',
            details: '周五',
            strength: 0.8,
            emotion: '开心',
          },
        ],
      };
    }
    if (endpoint === 'graph') return { nodes: [], edges: [] };
    if (endpoint === 'concepts') return { concepts: [] };
    if (endpoint === 'memories') return { memories: [] };
    if (endpoint === 'impressions') return { people: [] };
    return {};
  };
  await UI.showConceptPanel('e1', '张三');
  const conceptHtml = panelCapture.content;

  const match = conceptHtml.match(/UI\.showMemoryPanel\((\{[\s\S]*?\}), true\)/);
  let memoryObj = null;
  if (match) {
    memoryObj = vm.runInContext('(' + match[1] + ')', context);
  }

  let memoryPanelHtml = '';
  const origShowMemoryPanel = UI.showMemoryPanel.bind(UI);
  UI.showMemoryPanel = (memory, isEdit) => {
    origShowMemoryPanel(memory, isEdit);
    memoryPanelHtml = panelCapture.content;
  };
  if (memoryObj) {
    UI.showMemoryPanel(memoryObj, true);
  }

  function extractInputValue(source, id) {
    const input = new RegExp('id="' + id + '"[^>]*value="([^"]*)"').exec(source);
    if (input) return input[1];
    const area = new RegExp(
      'id="' + id + '"[^>]*>([\\s\\S]*?)<\\/textarea>'
    ).exec(source);
    return area ? area[1] : '';
  }
  for (const id of [
    'memContent',
    'memDetails',
    'memStrength',
    'memEmotion',
    'memElementId',
  ]) {
    getEl(id).value = extractInputValue(memoryPanelHtml, id);
  }

  let posted = null;
  bridge.postImpl = async (endpoint, body) => {
    posted = { endpoint, body };
    return { ok: true };
  };
  Graph.cy = {
    elements: () => ({ remove() {} }),
    add() {},
    layout: () => ({ run() {} }),
  };
  await App.updateMemory('m1');
  results.conceptPanel = {
    html: conceptHtml,
    memoryObj,
    memoryPanelHtml,
    postedBody: posted ? posted.body : null,
  };

  // --- 场景 1b：字段含引号/换行/HTML 字符时不截断属性，编辑往返内容不丢失 ---
  const specialMemory = {
    id: 'm_special',
    content: '内容"带\'引号&<tag>\n第二行',
    details: '细节"\'&<>\n换行',
    strength: 0.75,
    emotion: '开心"哈哈\'&<>\n换行',
    element_id: 'elem_special',
  };
  bridge.getImpl = async (endpoint, params) => {
    if (endpoint === 'memories' && params.element_id) {
      return { memories: [specialMemory] };
    }
    if (endpoint === 'graph') return { nodes: [], edges: [] };
    if (endpoint === 'concepts') return { concepts: [] };
    if (endpoint === 'memories') return { memories: [] };
    if (endpoint === 'impressions') return { people: [] };
    return {};
  };
  await UI.showConceptPanel('elem_special', '张三');
  const specialConceptHtml = panelCapture.content;
  const cardAttrMatch = /onclick="([^"]*)"/.exec(specialConceptHtml);
  let cardMemory = null;
  if (cardAttrMatch) {
    const decodedOnclick = decodeHtml(cardAttrMatch[1]);
    const objMatch = decodedOnclick.match(
      /UI\.showMemoryPanel\((\{[\s\S]*?\}), true\)/
    );
    if (objMatch) {
      cardMemory = vm.runInContext('(' + objMatch[1] + ')', context);
    }
  }

  let specialPanelHtml = '';
  UI.showMemoryPanel = (memory, isEdit) => {
    origShowMemoryPanel(memory, isEdit);
    specialPanelHtml = panelCapture.content;
  };
  if (cardMemory) {
    UI.showMemoryPanel(cardMemory, true);
  }
  const specialValues = {};
  const inputIds = ['memStrength', 'memEmotion', 'memElementId'];
  for (const id of inputIds) {
    const input = new RegExp('id="' + id + '"[^>]*value="([^"]*)"').exec(
      specialPanelHtml
    );
    specialValues[id] = input ? decodeHtml(input[1]) : '';
  }
  const areaIds = ['memContent', 'memDetails'];
  for (const id of areaIds) {
    const area = new RegExp(
      'id="' + id + '"[^>]*>([\\s\\S]*?)<\\/textarea>'
    ).exec(specialPanelHtml);
    specialValues[id] = area ? decodeHtml(area[1]) : '';
  }
  getEl('memContent').value = specialValues.memContent;
  getEl('memDetails').value = specialValues.memDetails;
  getEl('memStrength').value = specialValues.memStrength;
  getEl('memEmotion').value = specialValues.memEmotion;
  getEl('memElementId').value = specialValues.memElementId;

  posted = null;
  bridge.postImpl = async (endpoint, body) => {
    posted = { endpoint, body };
    return { ok: true };
  };
  Graph.cy = {
    elements: () => ({ remove() {} }),
    add() {},
    layout: () => ({ run() {} }),
  };
  const actualId = cardMemory ? cardMemory.id : specialMemory.id;
  await App.updateMemory(actualId);
  results.escapedFields = {
    cardAttrMatched: cardAttrMatch !== null,
    cardMemory,
    rawTagPresent: specialConceptHtml.includes('<tag>'),
    postedBody: posted ? posted.body : null,
    expected: {
      content: specialMemory.content,
      details: specialMemory.details,
      emotion: specialMemory.emotion,
      element_id: specialMemory.element_id,
      strength: specialMemory.strength,
    },
  };

  // --- 场景 2：印象详情 summary 为 null / 正常 score ---
  let impCapture = null;
  UI.showPanel = (title, content, footer) => {
    impCapture = { title, content, footer };
  };
  let impError = null;
  bridge.getImpl = async (endpoint, params) => {
    if (endpoint === 'impressions') {
      if (params.person === '无印象者') return { summary: null, memories: [] };
      return {
        summary: { name: '张三', score: 0.85, summary: '不错' },
        memories: [],
      };
    }
    return {};
  };
  try {
    await UI.showImpressionDetailPanel('无印象者');
  } catch (e) {
    impError = String(e && e.message ? e.message : e);
  }
  const nullHtml = impCapture ? impCapture.content : '';
  await UI.showImpressionDetailPanel('张三');
  const scoredHtml = impCapture ? impCapture.content : '';
  results.impression = {
    error: impError,
    nullHtml,
    scoredHtml,
  };

  // --- 场景 3：Graph.render 节点真实名 + 显示名，连接面板提示 ---
  let added = null;
  Graph.cy = {
    elements: () => ({ remove() {} }),
    add: (payload) => { added = payload; },
    layout: () => ({ run() {} }),
  };
  Graph.render({
    nodes: [{ id: 'e1', name: '张三', display_name: '张三(人物)', count: 2 }],
    edges: [],
  });

  let connCapture = null;
  UI.showPanel = (title, content, footer) => {
    connCapture = { title, content, footer };
  };
  UI.showCreateConnectionPanel('e1');
  results.graph = {
    nodeData: added && added.nodes && added.nodes[0] ? added.nodes[0].data : null,
    connectionHtml: connCapture ? connCapture.content : '',
  };

  process.stdout.write(JSON.stringify(results));
}

main().then(
  () => process.exit(0)
).catch((e) => {
  process.stderr.write(String((e && e.stack) || e));
  process.exit(1);
});
"""


@pytest.fixture(scope="module")
def frontend_results():
    env = dict(os.environ)
    env["MEMORA_APP_JS"] = str(APP_JS)
    proc = subprocess.run(
        [NODE, "-"],
        input=JS_HARNESS,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        cwd=str(ROOT),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


class TestConceptPanelMemory:
    def test_memory_card_keeps_emotion_on_edit(self, frontend_results):
        data = frontend_results["conceptPanel"]
        assert "emotion:'开心'" in data["html"]
        assert data["memoryObj"] is not None
        assert data["memoryObj"].get("emotion") == "开心"
        assert 'id="memEmotion" value="开心"' in data["memoryPanelHtml"]
        assert data["postedBody"] is not None
        assert data["postedBody"]["emotion"] == "开心"

    def test_special_chars_escaped_and_roundtrip(self, frontend_results):
        data = frontend_results["escapedFields"]
        assert data["cardAttrMatched"] is True
        assert data["cardMemory"] is not None
        assert data["rawTagPresent"] is False
        for key, value in data["expected"].items():
            assert data["cardMemory"].get(key) == value
        assert data["postedBody"] is not None
        for key, value in data["expected"].items():
            assert data["postedBody"].get(key) == value


class TestImpressionDetailPanel:
    def test_null_summary_renders_na(self, frontend_results):
        data = frontend_results["impression"]
        assert data["error"] is None
        assert "N/A" in data["nullHtml"]
        assert "无摘要" in data["nullHtml"]
        assert "无印象者" in data["nullHtml"]

    def test_number_score_formatted(self, frontend_results):
        data = frontend_results["impression"]
        assert "0.85" in data["scoredHtml"]


class TestGraphRenderAndConnectionPanel:
    def test_render_uses_real_name_and_display_label(self, frontend_results):
        node_data = frontend_results["graph"]["nodeData"]
        assert node_data["name"] == "张三"
        assert "张三(人物)" in node_data["label"]
        assert "(2)" in node_data["label"]

    def test_create_connection_panel_mentions_name_and_trait(self, frontend_results):
        html = frontend_results["graph"]["connectionHtml"]
        assert "目标概念 ID 或名称（新名称会创建新的 trait 概念）" in html


SCOPE_JS_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');

const appPath = process.env.MEMORA_APP_JS;
const code = fs.readFileSync(appPath, 'utf8');

function makeEl(id) {
  return {
    id,
    style: {},
    innerHTML: '',
    textContent: '',
    value: '',
    className: '',
    dataset: {},
    classList: { add() {}, remove() {}, contains() { return false; } },
    appendChild() {},
    addEventListener() {},
    focus() {},
    closest() { return null; },
  };
}

const elements = {};
function getEl(id) {
  if (!elements[id]) elements[id] = makeEl(id);
  return elements[id];
}

const document = {
  getElementById: (id) => getEl(id),
  querySelectorAll: () => [],
  querySelector: () => makeEl('query'),
  createElement: (tag) => makeEl(tag),
  addEventListener: () => {},
};

const bridge = {
  getImpl: async () => ({}),
  postImpl: async () => ({}),
};
const window = {
  AstrBotPluginPage: {
    apiGet: (endpoint, params) => bridge.getImpl(endpoint, params || {}),
    apiPost: (endpoint, body) => bridge.postImpl(endpoint, body || {}),
    ready: async () => {},
  },
};

const context = vm.createContext({
  window,
  document,
  console: { log() {}, error() {}, warn() {} },
  setTimeout,
  clearTimeout,
  confirm: () => true,
});

vm.runInContext(code, context, { filename: appPath });

const UI = window.UI;
const Store = window.Store;
const Graph = window.Graph;

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function emptyRenders() {
  return { graph: [], concepts: [], memories: [], impressions: [] };
}

async function testEmptyGraph() {
  const cleared = { count: 0 };
  const added = [];
  const renderLog = [];
  Graph.cy = {
    elements: () => ({ remove() { cleared.count++; } }),
    add: (payload) => { added.push(payload); },
    layout: () => ({ run() {} }),
  };
  const realRender = Graph.render;
  Graph.render = function (data) {
    renderLog.push(data);
    return realRender.call(Graph, data);
  };

  // A 群正常出图
  Store.group = 'A';
  bridge.getImpl = async (endpoint) => {
    if (endpoint === 'graph') {
      return {
        nodes: [{ id: 'a1', name: 'A节点', display_name: 'A节点(人物)', count: 1 }],
        edges: [],
      };
    }
    if (endpoint === 'concepts') return { concepts: [{ id: 'a1', name: 'A概念' }] };
    if (endpoint === 'memories') return { memories: [] };
    if (endpoint === 'impressions') return { people: [] };
    return {};
  };
  await Store.loadAll();
  const afterA = {
    graphData: Store.graphData,
    addedCount: added.length,
  };

  // 切到空 scope：graph 返回 error body
  bridge.getImpl = async (endpoint) => {
    if (endpoint === 'graph') return { error: '记忆图谱为空, 无法生成图谱' };
    if (endpoint === 'concepts') return { concepts: [] };
    if (endpoint === 'memories') return { memories: [] };
    if (endpoint === 'impressions') return { people: [] };
    return {};
  };
  Store.group = 'B';
  const clearBefore = cleared.count;
  const addBefore = added.length;
  await Store.loadAll();
  const errorBody = {
    graphData: Store.graphData,
    clearedDelta: cleared.count - clearBefore,
    addedDelta: added.length - addBefore,
    concepts: Store.concepts,
  };

  // graph 请求直接 reject
  bridge.getImpl = async (endpoint) => {
    if (endpoint === 'graph') throw new Error('graph failed');
    if (endpoint === 'concepts') return { concepts: [] };
    if (endpoint === 'memories') return { memories: [] };
    if (endpoint === 'impressions') return { people: [] };
    return {};
  };
  Store.group = 'C';
  const clearBeforeReject = cleared.count;
  await Store.loadAll();
  const rejected = {
    graphData: Store.graphData,
    clearedDelta: cleared.count - clearBeforeReject,
  };

  // A 群迟到错误不影响已切到 B 群的成功结果
  const pending = [];
  bridge.getImpl = (endpoint, params) => {
    const d = deferred();
    pending.push({ endpoint, group: params.group_id, done: false, ...d });
    return d.promise;
  };
  const takePending = (endpoint, group) => {
    const item = pending.find(
      (p) => !p.done && p.endpoint === endpoint && (!group || p.group === group)
    );
    if (!item) throw new Error('missing pending call ' + endpoint + ':' + group);
    item.done = true;
    return item;
  };

  Store.group = 'A';
  const pA = Store.loadAll();
  await flush();
  Store.group = 'B';
  const pB = Store.loadAll();
  await flush();

  takePending('graph', 'B').resolve({
    nodes: [{ id: 'b1', name: 'B节点', display_name: 'B节点(人物)', count: 1 }],
    edges: [],
  });
  await flush();
  takePending('concepts', 'B').resolve({ concepts: [{ id: 'b1', name: 'B概念' }] });
  await flush();
  takePending('memories', 'B').resolve({ memories: [] });
  await flush();
  takePending('impressions', 'B').resolve({ people: [] });
  await flush();
  await pB;

  const rendersBeforeLateError = renderLog.length;
  const clearedBeforeLateError = cleared.count;
  takePending('graph', 'A').reject(new Error('stale graph error'));
  await flush();
  let guardP = 0;
  while (pending.some((p) => !p.done) && guardP < 10) {
    const item = pending.find((p) => !p.done);
    item.done = true;
    item.resolve({ concepts: [], memories: [], people: [] });
    await flush();
    guardP++;
  }
  await pA;
  await flush();
  const lastRender = renderLog.length ? renderLog[renderLog.length - 1] : null;
  const lateError = {
    graphData: Store.graphData,
    lateClearedDelta: cleared.count - clearedBeforeLateError,
    lateRenderDelta: renderLog.length - rendersBeforeLateError,
    lastRenderNodes: lastRender ? (lastRender.nodes || []).map((n) => n.id) : null,
  };

  return { afterA, errorBody, rejected, lateError };
}

async function testScopeSwitch() {
  const renders = emptyRenders();
  Graph.render = (data) => renders.graph.push(data);
  UI.renderConcepts = (c) => renders.concepts.push(c);
  UI.renderMemories = (m) => renders.memories.push(m);
  UI.renderImpressions = (i) => renders.impressions.push(i);

  const dataFor = (group) => ({
    graph: {
      nodes: [{
        id: `n_${group}`,
        name: `节点${group}`,
        display_name: `节点${group}`,
        count: 1,
      }],
      edges: [],
    },
    concepts: { concepts: [{ id: `c_${group}`, name: `概念${group}` }] },
    memories: { memories: [{ id: `m_${group}`, content: `记忆${group}` }] },
    impressions: { people: [{ name: `人${group}` }] },
  });

  const calls = [];
  bridge.getImpl = (endpoint, params) => {
    const d = deferred();
    calls.push({ endpoint, group: params.group_id, done: false, ...d });
    return d.promise;
  };
  const resolveCall = async (endpoint, group, payload) => {
    for (let i = 0; i < 20; i++) {
      const item = calls.find(
        (c) => !c.done && c.endpoint === endpoint && c.group === group
      );
      if (item) {
        item.done = true;
        item.resolve(payload);
        await flush();
        return;
      }
      await flush();
    }
    throw new Error(`missing call ${endpoint}:${group}`);
  };

  Store.group = 'A';
  const pA = Store.loadAll();
  await flush();
  Store.group = 'B';
  const pB = Store.loadAll();
  await flush();

  // B 群的响应先全部返回
  await resolveCall('graph', 'B', dataFor('B').graph);
  await resolveCall('concepts', 'B', dataFor('B').concepts);
  await resolveCall('memories', 'B', dataFor('B').memories);
  await resolveCall('impressions', 'B', dataFor('B').impressions);
  await pB;

  // A 群 graph 迟到返回
  const callsBeforeLateA = calls.length;
  await resolveCall('graph', 'A', dataFor('A').graph);

  // 让旧实现可能因迟到响应而新发起的请求也完成，避免悬挂
  let guard = 0;
  while (calls.some((c) => !c.done) && guard < 10) {
    const item = calls.find((c) => !c.done);
    item.done = true;
    item.resolve(dataFor(item.group || Store.group)[item.endpoint] || {});
    await flush();
    guard++;
  }
  await pA;
  await flush();

  const scopeSwitch = {
    group: Store.group,
    graphData: Store.graphData,
    concepts: Store.concepts,
    memories: Store.memories,
    impressions: Store.impressions,
    lastGraphRender: renders.graph[renders.graph.length - 1] || null,
    callsBeforeLateA,
    callsAfterLateA: calls.length,
  };

  // 正常单群加载四类数据
  const requestedGroups = [];
  bridge.getImpl = async (endpoint, params) => {
    requestedGroups.push(params.group_id);
    return dataFor('C')[endpoint] || {};
  };
  Store.group = 'C';
  Store.graphData = { nodes: [], edges: [] };
  Store.concepts = [];
  Store.memories = [];
  Store.impressions = [];
  const normalRenders = emptyRenders();
  Graph.render = (data) => normalRenders.graph.push(data);
  UI.renderConcepts = (c) => normalRenders.concepts.push(c);
  UI.renderMemories = (m) => normalRenders.memories.push(m);
  UI.renderImpressions = (i) => normalRenders.impressions.push(i);
  await Store.loadAll();
  const normalLoad = {
    graphData: Store.graphData,
    concepts: Store.concepts,
    memories: Store.memories,
    impressions: Store.impressions,
    renderCounts: {
      graph: normalRenders.graph.length,
      concepts: normalRenders.concepts.length,
      memories: normalRenders.memories.length,
      impressions: normalRenders.impressions.length,
    },
    requestedGroups,
  };

  return { scopeSwitch, normalLoad };
}

async function main() {
  const results = {};
  results.emptyGraph = await testEmptyGraph();
  const scope = await testScopeSwitch();
  results.scopeSwitch = scope.scopeSwitch;
  results.normalLoad = scope.normalLoad;
  process.stdout.write(JSON.stringify(results));
}

main().then(
  () => { process.exitCode = 0; }
).catch((e) => {
  process.stderr.write(String((e && e.stack) || e));
  process.exitCode = 1;
});
"""


@pytest.fixture(scope="module")
def frontend_scope_results():
    env = dict(os.environ)
    env["MEMORA_APP_JS"] = str(APP_JS)
    proc = subprocess.run(
        [NODE, "-"],
        input=SCOPE_JS_HARNESS,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        cwd=str(ROOT),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


class TestScopeSwitchRace:
    def test_stale_scope_response_does_not_overwrite_new_scope(
        self, frontend_scope_results
    ):
        data = frontend_scope_results["scopeSwitch"]
        assert data["group"] == "B"
        assert data["graphData"]["nodes"][0]["id"] == "n_B"
        assert data["concepts"][0]["id"] == "c_B"
        assert data["memories"][0]["id"] == "m_B"
        assert data["impressions"][0]["name"] == "人B"
        assert data["lastGraphRender"]["nodes"][0]["id"] == "n_B"
        assert data["callsAfterLateA"] == data["callsBeforeLateA"]

    def test_single_scope_load_renders_all_sections(self, frontend_scope_results):
        data = frontend_scope_results["normalLoad"]
        assert data["graphData"]["nodes"][0]["id"] == "n_C"
        assert data["concepts"][0]["id"] == "c_C"
        assert data["memories"][0]["id"] == "m_C"
        assert data["impressions"][0]["name"] == "人C"
        assert data["renderCounts"] == {
            "graph": 1,
            "concepts": 1,
            "memories": 1,
            "impressions": 1,
        }
        assert data["requestedGroups"] == ["C", "C", "C", "C"]


class TestEmptyScopeGraph:
    def test_error_body_clears_stale_graph(self, frontend_scope_results):
        data = frontend_scope_results["emptyGraph"]
        assert data["afterA"]["graphData"]["nodes"][0]["id"] == "a1"
        body = data["errorBody"]
        assert body["graphData"] == {"nodes": [], "edges": []}
        assert body["clearedDelta"] >= 1
        assert body["addedDelta"] == 0
        assert body["concepts"] == []

    def test_rejected_graph_request_clears_stale_graph(self, frontend_scope_results):
        data = frontend_scope_results["emptyGraph"]["rejected"]
        assert data["graphData"] == {"nodes": [], "edges": []}
        assert data["clearedDelta"] >= 1

    def test_late_error_from_older_scope_keeps_new_graph(self, frontend_scope_results):
        data = frontend_scope_results["emptyGraph"]["lateError"]
        assert data["graphData"]["nodes"][0]["id"] == "b1"
        assert data["lateClearedDelta"] == 0
        assert data["lateRenderDelta"] == 0
        assert data["lastRenderNodes"] == ["b1"]
