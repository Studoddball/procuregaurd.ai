"""A tiny fake of streamlit / plotly used to smoke-test the page scripts without the real packages.

This checks that every page runs end-to-end on real data (pandas logic, imports, names, data
handling). It does NOT check visuals or real Streamlit/Plotly API behaviour - open the app for that.
"""
import runpy
import sys
import types
from unittest.mock import MagicMock


class StopExec(Exception):
    pass


class FakeCol(MagicMock):
    """Column / container: usable as a context manager, and widget calls delegate to the fake st."""
    st_ref = None

    def __getattr__(self, name):
        ref = FakeCol.st_ref
        if ref is not None and name in getattr(ref, "_delegate", ()):
            return getattr(ref, name)
        return super().__getattr__(name)


class State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class FakeUpload:
    def __init__(self, data: bytes):
        self._d = data

    def getvalue(self):
        return self._d


def make_streamlit(buttons=(), upload=None, text=None, state=None):
    st = types.ModuleType("streamlit")
    st.session_state = State(state or {})
    if text is not None:
        st.session_state["msg_text"] = text
    st.calls = []

    def _count(spec):
        return spec if isinstance(spec, int) else len(spec)

    FakeCol.st_ref = st
    st._delegate = {"selectbox", "radio", "multiselect", "text_input", "text_area", "checkbox", "button", "file_uploader"}
    st.columns = lambda spec, **k: [FakeCol() for _ in range(_count(spec))]
    st.tabs = lambda names, **k: [FakeCol() for _ in names]
    st.container = lambda **k: FakeCol()
    st.expander = lambda *a, **k: FakeCol()
    st.spinner = lambda *a, **k: FakeCol()

    def selectbox(label, options=(), *a, key=None, **k):
        opts = list(options)
        if key and key in st.session_state:
            return st.session_state[key]
        v = opts[0] if opts else None
        if key:
            st.session_state[key] = v
        return v

    def radio(label, options=(), *a, key=None, **k):
        return selectbox(label, options, key=key)

    def multiselect(label, options=(), default=None, **k):
        return list(default) if default is not None else []

    def stop():
        raise StopExec()

    st.selectbox, st.radio, st.multiselect = selectbox, radio, multiselect
    st.text_input = lambda *a, **k: ""
    st.text_area = lambda *a, key=None, **k: st.session_state.get(key, "")
    st.checkbox = lambda *a, **k: False
    st.button = lambda label, *a, **k: label in buttons
    st.file_uploader = lambda *a, **k: upload
    st.stop = stop
    st.Page = lambda *a, **k: MagicMock()
    st.navigation = lambda pages, **k: MagicMock()
    st.sidebar = MagicMock()
    for name in ["markdown", "write", "caption", "info", "warning", "error", "success", "subheader", "header",
                 "title", "dataframe", "plotly_chart", "download_button", "code", "divider", "set_page_config",
                 "metric", "json", "table", "text"]:
        setattr(st, name, MagicMock(name=name))
    return st


def install(st):
    sys.modules["streamlit"] = st
    px, go = MagicMock(name="px"), MagicMock(name="go")
    plotly = types.ModuleType("plotly")
    plotly.express, plotly.graph_objects = px, go
    sys.modules.update({"plotly": plotly, "plotly.express": px, "plotly.graph_objects": go})
    for m in [m for m in sys.modules if m == "utils.ui" or m.startswith("pages.")]:
        del sys.modules[m]


def run_page(path, **kw):
    st = make_streamlit(**kw)
    install(st)
    try:
        runpy.run_path(path, run_name="__main__")
    except StopExec:
        pass
    return st
