"""Offline tests: memory, tool plumbing and robustness (no Ollama needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from newcomer import tools  # noqa: E402
from newcomer.agent import NewcomerAgent, _parse_text_tool_call  # noqa: E402
from newcomer.memory import Memory  # noqa: E402
from newcomer.tools import ToolBox, _split_sections, html_to_text  # noqa: E402


@pytest.fixture
def memory(tmp_path):
    return Memory("tester", db_path=tmp_path / "mem.db")


@pytest.fixture
def agent(memory):
    a = NewcomerAgent(model="none", user_id="tester")
    a.memory = memory
    a.toolbox = ToolBox(memory)
    a.functions = a.toolbox.functions()
    return a


def test_memory_profile_roundtrip(memory):
    memory.remember("Destination City", "Mechelen")
    memory.remember("destination_city", "Antwerp")  # overwrite
    assert memory.profile() == {"destination_city": "Antwerp"}
    assert "destination_city: Antwerp" in memory.as_prompt()
    memory.forget("destination city")
    assert memory.profile() == {}


def test_memory_is_per_user(tmp_path):
    a = Memory("a", db_path=tmp_path / "m.db")
    b = Memory("b", db_path=tmp_path / "m.db")
    a.remember("name", "Alex")
    assert b.profile() == {}


def test_tasks(memory):
    memory.add_task("Register at the town hall", "2027-02-15")
    assert "already" in memory.add_task("register at the town hall")
    task = memory.tasks()[0]
    memory.set_task_status(task["id"], "done")
    assert memory.tasks(include_done=False) == []
    assert "no task" in memory.set_task_status(999)


def test_every_tool_has_a_schema(agent):
    names = {s["function"]["name"] for s in agent.schemas}
    assert names == set(agent.functions)


def test_run_tool_never_raises(agent, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(tools, "geocode", broken)
    assert agent.run_tool("weather_forecast", {"city": "X"}).startswith("Error")
    assert agent.run_tool("does_not_exist", {}).startswith("Error")
    assert agent.run_tool("remember", {"wrong": 1}).startswith("Error")
    assert agent.run_tool("remember", "{not json").startswith("Error")
    # Unknown extra arguments from the model are ignored.
    assert "Saved" in agent.run_tool("remember", {"key": "a", "value": "b", "x": 1})


def test_unknown_place_category(agent):
    result = agent.run_tool("find_places", {"category": "casino", "location": "Mechelen"})
    assert "Unknown category" in result


def test_text_tool_call_recovery():
    content = 'Sure! {"name": "list_tasks", "arguments": {}}'
    calls = _parse_text_tool_call(content, {"list_tasks"})
    assert calls[0]["function"]["name"] == "list_tasks"
    assert _parse_text_tool_call("no json here", {"list_tasks"}) is None
    assert _parse_text_tool_call('{"name": "rm_rf"}', {"list_tasks"}) is None


def test_wiki_sections_and_html():
    text = "Intro line\n== Understand ==\nHistory here\n=== Sub ===\nmore\n== Eat ==\nFries"
    sections = _split_sections(text)
    assert sections["__intro__"] == "Intro line"
    assert sections["Understand"] == "History here\nmore"
    assert sections["Eat"] == "Fries"
    html = "<html><script>x()</script><p>Hello</p> <nav>menu</nav><b>world</b></html>"
    assert html_to_text(html) == "Hello world"


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Resp:
    def __init__(self, message):
        self.message = message


def test_grounding_nudge_and_ollama_down(agent, monkeypatch):
    # 1st reply: long answer without tools -> nudged; 2nd: short answer.
    replies = iter([_Msg("x" * 500), _Msg("Short answer.")])
    monkeypatch.setattr(agent, "_chat", lambda *a, **k: _Resp(next(replies)))
    assert agent.ask("Tell me about the city").text == "Short answer."

    def down(*_a, **_k):
        raise ConnectionError("refused")

    monkeypatch.setattr(agent, "_chat", down)
    reply = agent.ask("hello")
    assert "could not reach Ollama" in reply.text
