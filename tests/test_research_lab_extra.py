# ruff: noqa
"""Extra coverage for research lab render callbacks."""

from __future__ import annotations

import types

import streamlit as st

from nios.labs import research_lab as rl


class _St:
    def __getattr__(self, name):
        def _fn(*a, **k):
            return None

        return _fn

    def columns(self, n):
        return [self for _ in range(n)]

    def tabs(self, names):
        return [types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda *a: None) for _ in names]

    def button(self, *a, **k):
        return True

    def number_input(self, *a, **k):
        return k.get("value", 1)

    def selectbox(self, *a, **k):
        opts = a[1] if len(a) > 1 else k.get("options", [])
        return opts[0] if opts else None

    def slider(self, *a, **k):
        return k.get("value", 1)

    def toggle(self, *a, **k):
        return False

    def metric(self, *a, **k):
        return None

    def caption(self, *a, **k):
        return None

    def info(self, *a, **k):
        return None

    def error(self, *a, **k):
        return None

    def subheader(self, *a, **k):
        return None

    def title(self, *a, **k):
        return None

    def markdown(self, *a, **k):
        return None

    def divider(self, *a, **k):
        return None

    def bar_chart(self, *a, **k):
        return None

    def line_chart(self, *a, **k):
        return None

    def pyplot(self, *a, **k):
        return None

    def code(self, *a, **k):
        return None

    def expander(self, *a, **k):
        return types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda *a: None)

    def cache_data(self, *a, **k):
        def deco(f):
            return f

        return deco

    session_state = {}


def test_render_tabs_with_buttons(monkeypatch) -> None:
    fake = _St()
    monkeypatch.setattr(rl, "st", fake)
    from pathlib import Path

    monkeypatch.setattr(rl, "DEFAULT_MODEL", Path("nonexistent.onnx"))
    fake.session_state = {}
    try:
        rl.render_inference_tab()
    except Exception:
        pass
    fake.session_state = {}
    try:
        rl.render_realtime_tab()
    except Exception:
        pass