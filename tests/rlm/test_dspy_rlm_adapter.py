"""Tests for DSPy native RLM framework adapter."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from rlm_code.rlm.frameworks.base import FrameworkEpisodeResult
from rlm_code.rlm.frameworks.dspy_rlm_adapter import DSPyRLMFrameworkAdapter


def test_doctor_reports_missing_dspy():
    adapter = DSPyRLMFrameworkAdapter(workdir="/tmp/w")
    with patch.dict(sys.modules, {"dspy": None}):
        ok, detail = adapter.doctor()
    assert ok is False
    assert "not installed" in detail


def test_doctor_reports_missing_rlm_feature():
    adapter = DSPyRLMFrameworkAdapter(workdir="/tmp/w")
    fake_dspy = ModuleType("dspy")
    with patch.dict(sys.modules, {"dspy": fake_dspy}):
        ok, detail = adapter.doctor()
    assert ok is False
    assert "does not expose dspy.RLM" in detail


def _install_fake_dspy(*, history=None, capture=None):
    class _FakeLM:
        def __init__(self, model_spec: str):
            self.model_spec = model_spec

    class _FakeRLM:
        def __init__(self, signature: str, max_iters: int, sub_lm):  # noqa: ARG002
            self.signature = signature
            self.max_iters = max_iters
            self.sub_lm = sub_lm
            if capture is not None:
                capture["max_iters"] = max_iters
                capture["sub_lm"] = sub_lm

        def __call__(self, *, context, query, history=None):  # noqa: ARG002
            if capture is not None:
                capture["context"] = context
                capture["query"] = query
                capture["history"] = history
            returned_history = history
            return SimpleNamespace(answer="dspy rlm result", history=returned_history)

    fake_dspy = ModuleType("dspy")
    fake_dspy.LM = _FakeLM
    fake_dspy.RLM = _FakeRLM
    fake_dspy.settings = SimpleNamespace(lm=None)

    @contextmanager
    def _ctx(lm):  # noqa: ARG001
        yield

    fake_dspy.context = _ctx
    return fake_dspy


def test_run_episode_with_mocked_dspy():
    adapter = DSPyRLMFrameworkAdapter(workdir="/tmp/w")
    capture: dict = {}
    fake_dspy = _install_fake_dspy(capture=capture)
    connector = SimpleNamespace(current_model="gpt-4o-mini", model_type="openai")

    with patch.dict(sys.modules, {"dspy": fake_dspy}):
        result = adapter.run_episode(
            task="test task",
            llm_connector=connector,
            max_steps=4,
            exec_timeout=30,
            workdir="/tmp/w",
        )

    assert isinstance(result, FrameworkEpisodeResult)
    assert result.completed is True
    assert result.final_response == "dspy rlm result"
    assert result.metadata["framework"] == "dspy-rlm"
    assert capture["max_iters"] == 4
    assert capture["query"] == "test task"


def test_run_episode_history_passthrough():
    adapter = DSPyRLMFrameworkAdapter(workdir="/tmp/w")
    capture: dict = {}
    fake_dspy = _install_fake_dspy(capture=capture)
    incoming = SimpleNamespace(
        messages=[{"role": "user", "content": "prior"}],
        model_dump_json=lambda: '{"messages":[{"role":"user","content":"prior"}]}',
    )
    connector = SimpleNamespace(current_model="gpt-4o-mini", model_type="openai")

    with patch.dict(sys.modules, {"dspy": fake_dspy}):
        result = adapter.run_episode(
            task="what next",
            llm_connector=connector,
            max_steps=3,
            exec_timeout=30,
            workdir="/tmp/w",
            context={"workdir": "/tmp/w", "history": incoming, "note": "keep-me"},
        )

    assert capture["history"] is incoming
    assert capture["context"] == {"workdir": "/tmp/w", "note": "keep-me"}
    assert result.metadata["history_json"] == '{"messages":[{"role":"user","content":"prior"}]}'
    assert result.steps[0].observation["history_json"] == result.metadata["history_json"]


def test_coerce_and_serialize_real_dspy_history():
    import dspy

    saved = dspy.History(messages=[]).model_dump_json()
    loaded = DSPyRLMFrameworkAdapter._coerce_history(saved)
    assert isinstance(loaded, dspy.History)
    assert loaded.messages == []
    reloaded = DSPyRLMFrameworkAdapter._coerce_history({"messages": []})
    assert isinstance(reloaded, dspy.History)
    assert DSPyRLMFrameworkAdapter._serialize_history(reloaded) == saved


def test_real_dspy_35_constructs_lm_and_rlm():
    import importlib.metadata

    import dspy

    version = importlib.metadata.version("dspy")
    assert version.startswith("3.5"), version

    adapter = DSPyRLMFrameworkAdapter(workdir="/tmp/w")
    ok, detail = adapter.doctor()
    assert ok is True
    assert "available" in detail

    lm = adapter._resolve_lm(
        dspy=dspy,
        model_name="gpt-4o-mini",
        provider="openai",
        llm_connector=SimpleNamespace(current_model="gpt-4o-mini", model_type="openai"),
    )
    assert isinstance(lm, dspy.LM)

    rlm = dspy.RLM("context, query -> answer", max_iters=2, sub_lm=lm)
    assert rlm.max_iters == 2
    assert rlm.sub_lm is lm
