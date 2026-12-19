"""
图谱可视化测试：prepare_graph_data 边 id、图谱渲染标签与 figure 关闭。
"""

import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import load_plugin_modules

mods = load_plugin_modules(
    [
        "storage.repository",
        "domain.models",
        "domain.prompts",
        "domain.scoring",
        "application.recall",
        "application.visualization",
        "web.api",
    ]
)
repo_mod = mods["memora.storage.repository"]
models = mods["memora.domain.models"]
visualization = mods["memora.application.visualization"]
api_mod = mods["memora.web.api"]


def _repo_with_graph(tmp_path):
    repo = repo_mod.MemoryRepository(str(tmp_path / "t.db"))
    now = time.time()
    person = repo.get_or_create_element("g1", "小明", "person", now)
    place = repo.get_or_create_element("g1", "公园", "place", now)
    mem = models.Memory(
        id="m1", scope_id="g1", content="小明去了公园",
        created_at=now, last_accessed=now,
    )
    repo.upsert_memory(mem)
    repo.link_memory_element(mem.id, person.id, "subject")
    repo.upsert_connection(person.id, place.id, "常去", now)
    return repo, person, place


class _FakeNodesView:
    def __init__(self, graph):
        self._graph = graph

    def __iter__(self):
        return iter(self._graph._nodes)

    def __call__(self):
        return self

    def __getitem__(self, node):
        return self._graph._nodes[node]


class _FakeGraph:
    def __init__(self):
        self._nodes = {}
        self._edges = []

    def add_node(self, node, **attrs):
        self._nodes.setdefault(node, {}).update(attrs)

    def add_edge(self, u, v):
        self._edges.append((u, v))

    def number_of_nodes(self):
        return len(self._nodes)

    @property
    def nodes(self):
        return _FakeNodesView(self)


class _FakeAx:
    def set_axis_off(self):
        pass

    def set_title(self, *args, **kwargs):
        pass


class _FakeFig:
    def savefig(self, path, **kwargs):
        with open(path, "wb") as f:
            f.write(b"png")


def _install_stubs(monkeypatch, *, fail_edges=False):
    calls = {"close": 0, "edge_kwargs": None, "label_kwargs": None}
    fig = _FakeFig()
    ax = _FakeAx()

    plt = types.ModuleType("matplotlib.pyplot")

    def subplots(*args, **kwargs):
        return fig, ax

    def close(f):
        assert f is fig
        calls["close"] += 1

    plt.subplots = subplots
    plt.close = close

    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **k: None
    mpl.pyplot = plt

    def spring_layout(G, seed=None, k=None, **kwargs):
        return {n: [float(i), float(i)] for i, n in enumerate(G._nodes)}

    def draw_networkx_edges(G, pos, **kwargs):
        calls["edge_kwargs"] = kwargs
        if fail_edges:
            raise RuntimeError("draw failed")

    def draw_networkx_nodes(G, pos, **kwargs):
        pass

    def draw_networkx_labels(G, pos, **kwargs):
        calls["label_kwargs"] = kwargs

    nx = types.ModuleType("networkx")
    nx.Graph = _FakeGraph
    nx.spring_layout = spring_layout
    nx.draw_networkx_edges = draw_networkx_edges
    nx.draw_networkx_nodes = draw_networkx_nodes
    nx.draw_networkx_labels = draw_networkx_labels

    monkeypatch.setitem(sys.modules, "matplotlib", mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    monkeypatch.setitem(sys.modules, "networkx", nx)
    return calls


class TestPrepareGraphData:
    def test_node_exposes_real_name_and_display_name(self, tmp_path):
        repo, person, _place = _repo_with_graph(tmp_path)
        try:
            data = visualization.prepare_graph_data(repo, "g1")
        finally:
            repo.close()
        node = next(n for n in data["nodes"] if n["id"] == person.id)
        assert node["name"] == "小明"
        assert node["display_name"] == "小明(人物)"
        assert node["category"] == "person"
        assert node["count"] == 1

    def test_edge_has_conn_id_compatible_with_web_api(self, tmp_path):
        repo, _person, _place = _repo_with_graph(tmp_path)
        try:
            conn = repo.list_connections("g1")[0]
            data = visualization.prepare_graph_data(repo, "g1")
        finally:
            repo.close()
        assert data["error"] is None
        assert len(data["edges"]) == 1
        edge = data["edges"][0]
        expected = f"{conn['from_element']}|{conn['to_element']}"
        assert edge["id"] == expected
        assert api_mod.MemoryWebAPI._parse_conn_id(edge["id"]) == (
            conn["from_element"],
            conn["to_element"],
        )


class TestGenerateGraphImage:
    def test_labels_use_display_name_and_close_figure(self, tmp_path, monkeypatch):
        repo, person, place = _repo_with_graph(tmp_path)
        calls = _install_stubs(monkeypatch)
        try:
            out = visualization.generate_graph_image_sync(
                repo, "g1", str(tmp_path / "out")
            )
        finally:
            repo.close()
        assert out is not None and Path(out).exists()
        assert calls["close"] == 1
        labels = calls["label_kwargs"]["labels"]
        assert labels[person.id] == "小明(人物)"
        assert labels[place.id] == "公园(场所)"

    def test_closes_figure_on_draw_error(self, tmp_path, monkeypatch):
        repo, _person, _place = _repo_with_graph(tmp_path)
        calls = _install_stubs(monkeypatch, fail_edges=True)
        try:
            with pytest.raises(RuntimeError):
                visualization.generate_graph_image_sync(
                    repo, "g1", str(tmp_path / "out")
                )
        finally:
            repo.close()
        assert calls["close"] == 1

    def test_closes_figure_on_makedirs_error(self, tmp_path, monkeypatch):
        repo, _person, _place = _repo_with_graph(tmp_path)
        calls = _install_stubs(monkeypatch)

        def _boom(*args, **kwargs):
            raise FileNotFoundError("no dir")

        monkeypatch.setattr(visualization.os, "makedirs", _boom)
        try:
            with pytest.raises(OSError):
                visualization.generate_graph_image_sync(
                    repo, "g1", str(tmp_path / "out")
                )
        finally:
            repo.close()
        assert calls["close"] == 1
