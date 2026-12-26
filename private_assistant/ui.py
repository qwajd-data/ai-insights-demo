"""Streamlit UI for the Private AI Assistant demo.

Use as a page module:   from private_assistant import render ; render()
All session-state keys start with ``pa_`` so this page can live inside a larger multipage app.
"""
from __future__ import annotations

import os
import time
import uuid
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from lucidpath.styles import inject, page_header

from . import core
from .packs import PACKS, pack_files, SAMPLE_DIR

BRAND = "Lucid Path Advisory"
LOCAL_MODE = "Local / offline (default)"
BYO_MODE = "Bring your own key (optional)"
ALLOW_PRIVATE = os.environ.get("PA_ALLOW_PRIVATE_ENDPOINTS", "") == "1"
DEFAULT_IDLE_MIN = 15

CSS = """
<style>
.pa-chipbar{font-size:.85rem;color:#4B5563;margin:.4rem 0 .15rem 0}
.pa-badge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:.78rem;font-weight:600;margin-right:6px}
.pa-green{background:#e3f6ee;color:#0b6b46}
.pa-amber{background:#fff1dc;color:#9a5b00}
.pa-grey{background:#eef0f3;color:#4a5260}
.pa-status{color:#4B5563;font-size:.88rem;margin:0 0 .85rem 0}
div[data-testid="stSidebar"] .stButton button{width:100%}
</style>
"""

# ----------------------------------------------------------------------------------
# Model cache: the embedding model holds NO user data and may be shared across sessions.
# ----------------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _shared_embedder():
    return core.try_load_embedder()


# ----------------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------------


def _init_state():
    ss = st.session_state
    ss.setdefault("pa_nonce", 0)
    ss.setdefault("pa_session_id", uuid.uuid4().hex[:8])
    ss.setdefault("pa_index", core.SessionIndex(None))
    ss.setdefault("pa_messages", [])
    ss.setdefault("pa_audit", [])
    ss.setdefault("pa_seen", set())
    ss.setdefault("pa_loaded_pack", None)
    ss.setdefault("pa_upload_notes", [])
    ss.setdefault("pa_last_active", time.time())
    ss.setdefault("pa_mode", LOCAL_MODE)
    ss.setdefault("pa_redact", True)
    ss.setdefault("pa_topk", 4)
    ss.setdefault("pa_idle_min", DEFAULT_IDLE_MIN)
    ss.setdefault("pa_engine_semantic", True)
    ss.setdefault("pa_pending", None)
    ss.setdefault("pa_wipe_note", "")


def _wipe(note: str = "All session data wiped."):
    """Drop everything this session holds (index, chat, audit, keys, upload tracking)."""
    ss = st.session_state
    idx = ss.get("pa_index")
    if idx is not None:
        idx.clear()
    nonce = ss.get("pa_nonce", 0) + 1
    for k in [k for k in ss.keys() if isinstance(k, str) and k.startswith("pa_")]:
        del ss[k]
    ss["pa_nonce"] = nonce
    ss["pa_wipe_note"] = note
    import gc

    gc.collect()


def _request_wipe(note: str):
    st.session_state["pa_do_wipe"] = note


def _chip_clicked():
    ss = st.session_state
    q = ss.get("pa_chip")
    if q:
        ss.pa_pending = q
    ss["pa_chip"] = None


def _quick_load(key: str):
    st.session_state["pa_pack_sel"] = key


def _fmt_time() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _host(url: str) -> str:
    try:
        return urlparse(url).hostname or "endpoint"
    except Exception:
        return "endpoint"


# ----------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------


def _sidebar(embedder):
    ss = st.session_state
    idx: core.SessionIndex = ss.pa_index
    with st.sidebar:
        st.markdown("**Documents**")
        keys = list(PACKS.keys())
        st.selectbox(
            "Sample document pack",
            ["none"] + keys,
            format_func=lambda k: "Choose a sample pack…" if k == "none" else PACKS[k]["label"],
            key="pa_pack_sel",
        )
        st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "txt", "md", "csv"],
            accept_multiple_files=True,
            key=f"pa_uploader_{ss.pa_nonce}",
            help=f"PDF, DOCX, TXT, MD, or CSV. Processed in memory only. Up to {core.MAX_FILES} files, {core.MAX_FILE_MB} MB each. "
                 "Do not upload confidential data to this public demo.",
        )

        if idx.files:
            with st.expander(f"Loaded ({len(idx.files)} file{'s' if len(idx.files) != 1 else ''} · {len(idx.chunks)} passages)", expanded=False):
                for n, m in idx.files.items():
                    st.caption(f"{n} ({m['chunks']} passages)")
        for note in ss.pa_upload_notes:
            st.warning(note)

        with st.expander("Download sample files"):
            for k, p in PACKS.items():
                for n in p["files"]:
                    f = SAMPLE_DIR / n
                    if f.exists():
                        st.download_button(n, f.read_bytes(), file_name=n, key=f"pa_dl_{n}", width="stretch")

        st.divider()
        st.markdown("**Answer mode**")
        st.radio("Answer mode", [LOCAL_MODE, BYO_MODE], key="pa_mode", label_visibility="collapsed")
        if ss.pa_mode == LOCAL_MODE:
            st.caption("Answers are quoted from your documents. Nothing is sent to an API.")
        else:
            st.text_input("Base URL", key="pa_base_url", placeholder="https://api.openai.com/v1",
                          help="OpenAI-compatible endpoint: OpenAI, Azure OpenAI, or a self-hosted server.")
            st.text_input("API key", key="pa_api_key", type="password", help="Held in this session's memory only. Never stored or logged.")
            st.text_input("Model", key="pa_model", placeholder="gpt-4o-mini")
            with st.expander("Azure / advanced"):
                st.selectbox("Auth header", ["Bearer", "api-key (Azure)"], key="pa_auth_style")
                st.text_input("api-version (Azure only)", key="pa_api_version", placeholder="2024-06-01")
            st.warning(
                "Your question plus the top matching passages (about "
                f"{ss.pa_topk} excerpts) go to the endpoint you enter. Full documents stay here.")

        st.divider()
        st.markdown("**Privacy**")
        st.toggle("Redact PII before sending to an LLM", key="pa_redact",
                  help="Emails, phone numbers, SSNs, card numbers, dates of birth and account IDs become placeholders like [EMAIL_1] "
                       "before sending, and are restored only on your screen.")
        if core.presidio_available():
            st.caption("Presidio is installed: names and places are also masked.")
        else:
            st.caption("Rules-based redaction is active.")
        st.slider("Passages to retrieve", 2, 8, key="pa_topk")
        st.slider("Auto-wipe after idle (minutes)", 5, 60, key="pa_idle_min", step=5)
        if embedder is not None:
            st.toggle("Semantic search", key="pa_engine_semantic",
                      help="Uses a local MiniLM model. Off uses keyword search only. Both run on this server.")
        else:
            st.caption("Semantic model unavailable; using keyword search.")

        st.button("Wipe my data now", type="primary", key="pa_wipe_btn", on_click=_wipe, width="stretch",
                  help="Clears documents, index, chat, audit log and any API key from this session.")
        _idle_watch()


@st.fragment(run_every=30)
def _idle_watch():
    ss = st.session_state
    left = ss.get("pa_idle_min", DEFAULT_IDLE_MIN) * 60 - (time.time() - ss.get("pa_last_active", time.time()))
    has_data = bool(ss.get("pa_index") and ss.pa_index.files) or bool(ss.get("pa_messages"))
    if left <= 0 and has_data:
        _request_wipe("Session was idle, so everything was wiped automatically.")
        st.rerun()
    st.caption(f"Auto-wipe in about {max(1, int(left // 60) + 1)} min of inactivity")


# ----------------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------------


def _ingest(embedder):
    ss = st.session_state
    idx: core.SessionIndex = ss.pa_index
    new_emb = embedder if (embedder is not None and ss.get("pa_engine_semantic", True)) else None
    if new_emb is not idx.embedder:
        idx.embedder = new_emb
        idx._dirty = True

    # sample pack
    sel = ss.get("pa_pack_sel", "none")
    if sel != (ss.pa_loaded_pack or "none"):
        if ss.pa_loaded_pack:
            idx.remove_source(f"pack:{ss.pa_loaded_pack}")
        ss.pa_loaded_pack = None
        if sel in PACKS:
            for name, data in pack_files(sel):
                idx.add_file(name, data, f"pack:{sel}")
            ss.pa_loaded_pack = sel
        ss.pa_messages = []  # a new pack starts a fresh conversation (the audit log keeps the full history)

    # uploads (bytes stay in Streamlit's in-memory upload manager, never on disk)
    files = st.session_state.get(f"pa_uploader_{ss.pa_nonce}") or []
    current = {(f.name, f.size) for f in files}
    names = {f.name for f in files}
    for n in [n for n, m in idx.files.items() if m["source"] == "upload" and n not in names]:
        idx.remove_file(n)  # user removed it from the uploader
    ss.pa_seen = {k for k in ss.pa_seen if k in current}
    if not files:
        ss.pa_upload_notes = []
    for f in files:
        key = (f.name, f.size)
        if key in ss.pa_seen:
            continue
        ss.pa_seen.add(key)
        ok, msg = idx.add_file(f.name, f.getvalue(), "upload")
        if not ok:
            ss.pa_upload_notes.append(f"{f.name}: {msg}")


# ----------------------------------------------------------------------------------
# Answering
# ----------------------------------------------------------------------------------


def _byo_config_error() -> str:
    ss = st.session_state
    if not ss.get("pa_base_url") or not ss.get("pa_api_key") or not ss.get("pa_model"):
        return "Enter a base URL, API key and model name in the sidebar to use this mode."
    ok, why = core.endpoint_is_allowed(ss.pa_base_url, allow_private=ALLOW_PRIVATE)
    return "" if ok else why


def _answer(question: str) -> dict:
    ss = st.session_state
    idx: core.SessionIndex = ss.pa_index
    t0 = time.time()
    audit = {"Time": _fmt_time(), "Question": question, "Mode": "Local" if ss.pa_mode == LOCAL_MODE else "Bring-your-own-key",
             "Retrieved": "", "Redaction": "n/a (nothing sent)", "Left sandbox?": "No", "Engine": idx.engine}
    if not idx.chunks:
        ss.pa_audit.append({**audit, "Retrieved": "(no documents loaded)"})
        return {"role": "assistant", "content": "No documents are loaded yet. Pick a sample pack or upload a file in the sidebar, then ask me anything about it.",
                "sources": [], "badge": ("grey", "No documents")}

    retrieval = idx.search(question, k=ss.pa_topk)
    if not retrieval.relevant:
        ss.pa_audit.append({**audit, "Retrieved": "(nothing relevant found; no answer generated)"})
        return {"role": "assistant",
                "content": "I couldn't find anything about that in your documents, so I won't guess. "
                           "Try rephrasing, or add a document that covers it.",
                "sources": [], "badge": ("grey", "No relevant passage found · nothing sent anywhere")}

    retrieved_txt = "; ".join(f"{h.chunk.file} ({h.chunk.short_locator})" for h in retrieval.hits)
    sources = [{"n": i + 1, "file": h.chunk.file, "locator": h.chunk.locator, "text": h.chunk.text.replace("• ", "- "),
                "score": h.score} for i, h in enumerate(retrieval.hits)]
    audit["Retrieved"] = retrieved_txt

    if ss.pa_mode == BYO_MODE:
        err = _byo_config_error()
        if err:
            ss.pa_audit.append({**audit, "Redaction": "n/a (not sent)", "Left sandbox?": "No (blocked: " + err + ")"})
            return {"role": "assistant", "content": f"⚠️ {err}", "sources": [], "badge": ("amber", "Not sent")}
        redactor = core.Redactor(use_presidio=core.presidio_available()) if ss.pa_redact else None
        ctx = idx.build_context(retrieval)
        messages, nchars, masked = core.build_llm_messages(question, ctx, redactor)
        host = _host(ss.pa_base_url)
        try:
            raw = core.call_llm(ss.pa_base_url, ss.pa_api_key, ss.pa_model, messages,
                                auth_style=ss.get("pa_auth_style", "Bearer"), api_version=ss.get("pa_api_version", ""))
            text = core.link_citations(redactor.restore(raw) if redactor else raw, ctx)
            ss.pa_audit.append({**audit, "Redaction": (f"ran, {masked} item(s) masked" if redactor else "OFF (you turned it off)"),
                                "Left sandbox?": f"Yes → {host}: question + {len(ctx)} passages, {nchars:,} chars"})
            badge = ("amber", f"LLM answer via {host} · redaction {'on, ' + str(masked) + ' masked' if redactor else 'OFF'} · {time.time() - t0:.1f}s")
            return {"role": "assistant", "content": text, "sources": sources, "badge": badge}
        except core.LLMError as e:
            fallback, _ = idx.extractive_answer(question, retrieval)
            ss.pa_audit.append({**audit, "Redaction": (f"ran, {masked} item(s) masked" if redactor else "OFF"),
                                "Left sandbox?": f"Attempted → {host} (failed: {e}). Fell back to local answer."})
            return {"role": "assistant", "content": f"⚠️ The LLM endpoint failed ({e}). Showing the local extractive answer instead.\n\n{fallback}",
                    "sources": sources, "badge": ("amber", f"Endpoint error · local fallback")}

    text, used = idx.extractive_answer(question, retrieval)
    if not text:
        ss.pa_audit.append({**audit, "Retrieved": retrieved_txt + " (no sentence matched closely)"})
        return {"role": "assistant", "content": "I found related sections but no sentence that clearly answers this, so I won't guess. See the passages below.",
                "sources": sources, "badge": ("grey", "Low confidence")}
    ss.pa_audit.append(audit)
    return {"role": "assistant", "content": text, "sources": sources,
            "badge": ("green", f"Extractive answer · quoted from your documents, no AI model used · nothing left this session · {time.time() - t0:.1f}s")}


def _render_message(m: dict, i: int):
    with st.chat_message(m["role"]):
        if m.get("badge"):
            color, label = m["badge"]
            st.markdown(f"<span class='pa-badge pa-{color}'>{label}</span>", unsafe_allow_html=True)
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])} passages)"):
                for s in m["sources"]:
                    st.markdown(f"**[{s['n']}] {s['file']}** · {s['locator']} · relevance {s['score']:.2f}")
                    st.markdown("\n".join("> " + ln for ln in s["text"].splitlines()))


# ----------------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------------


def _status_line():
    ss = st.session_state
    idx: core.SessionIndex = ss.pa_index
    byo = ss.pa_mode == BYO_MODE
    if byo:
        redact = "redaction on" if ss.pa_redact else "redaction off"
        st.markdown(
            f"<p class='pa-status'><span class='pa-badge pa-amber'>Bring-your-own-key</span>"
            f"<span class='pa-badge pa-{'green' if ss.pa_redact else 'amber'}'>{redact}</span>"
            f" {len(idx.files)} file(s) · {len(idx.chunks)} passages in this session</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<p class='pa-status'><span class='pa-badge pa-green'>Local mode</span>"
            f" {len(idx.files)} file(s) · {len(idx.chunks)} passages · search: {idx.engine}</p>",
            unsafe_allow_html=True,
        )


def _sandbox_details():
    ss = st.session_state
    byo = ss.pa_mode == BYO_MODE
    st.markdown("**Where data lives**")
    st.write("Documents stay in this session's memory. Nothing is written to disk or a database.")
    st.write(f"Session `{ss.pa_session_id}` has its own index. Other visitors cannot see it.")
    if byo:
        st.write("Only your question and the top passages go to the endpoint you entered, after PII redaction.")
    else:
        st.write("Local mode makes no outbound calls.")
    st.write(f"Data is erased by Wipe my data, after {ss.pa_idle_min} idle minutes, or when you close the tab.")


def _audit_tab():
    ss = st.session_state
    idx: core.SessionIndex = ss.pa_index
    _sandbox_details()
    st.divider()
    st.markdown("**Audit log**")
    st.caption("Each question, what was retrieved, whether redaction ran, and whether anything left this session.")
    audit = ss.pa_audit
    a, b, c, d = st.columns(4)
    a.metric("Questions asked", len(audit))
    b.metric("Times data left sandbox", sum(1 for r in audit if str(r["Left sandbox?"]).startswith(("Yes", "Attempted"))))
    c.metric("Files in memory", len(idx.files))
    d.metric("Passages indexed", len(idx.chunks))
    if audit:
        df = pd.DataFrame(audit)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download audit log", df.to_csv(index=False).encode(), "audit_log.csv", "text/csv", key="pa_dl_audit")
    else:
        st.caption("No questions yet.")
    st.divider()
    st.markdown("**PII redaction preview**")
    sample = ("Patient Jane Q. Sample, DOB: 04/12/1985, SSN 123-45-6789, cell (713) 555-0142, "
              "email jane.sample@example.com, member ID GPH-554-210-77.")
    txt = st.text_area("Text to mask", sample, height=90, key="pa_redact_test")
    out, counts = core.redact_preview(txt)
    st.code(out, language=None)
    st.caption("Masked: " + (", ".join(f"{v} × {k}" for k, v in counts.items()) if counts else "nothing found") +
               ". Placeholders are restored only on your screen after the model replies.")
    st.button("Wipe my data now", key="pa_wipe_btn2", on_click=_wipe, type="primary")


def _how_tab():
    st.markdown("""
1. **Ingest.** Files are read in memory and split into passages that keep the file name, page, and section heading.
2. **Index.** Passages are indexed with a local keyword model and a small local embedding model. Nothing is sent to an embedding service.
3. **Retrieve.** The question finds the best passages. If none are relevant enough, the assistant says so instead of guessing.
4. **Answer.** In local mode the answer is quoted from your passages, with sources. In bring-your-own-key mode only the redacted question and top passages go to the endpoint you choose.
5. **Audit and erase.** Each question is logged for this session and wiped on demand, on idle, or when you leave.
""")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#E6F2F2", color="#0F6E6E", fontname="Helvetica"];
 Docs [label="Your documents\\n(in memory)"]; Idx [label="Private index\\n(this session only)"]; Q [label="Your question"];
 R [label="Retrieve top passages"]; Red [label="PII redaction", fillcolor="#FFF1DC", color="#9a5b00"];
 Loc [label="Local answer\\n(extractive, offline)"]; LLM [label="Optional: your own\\nLLM endpoint", fillcolor="#FFF1DC", color="#9a5b00"];
 Docs -> Idx; Q -> R; Idx -> R; R -> Loc; R -> Red [style=dashed]; Red -> LLM [style=dashed]; }
""")


# ----------------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------------


def render(brand: str = BRAND):
    ss = st.session_state
    inject()
    st.markdown(CSS, unsafe_allow_html=True)

    # pending wipe requests (idle watcher) and idle timeout checks happen before any widget is created
    if "pa_do_wipe" in ss:
        note = ss["pa_do_wipe"]
        _wipe(note)
    _init_state()
    idle_for = time.time() - ss.pa_last_active
    if idle_for > ss.pa_idle_min * 60 and (ss.pa_index.files or ss.pa_messages):
        _wipe("Session was idle, so everything was wiped automatically.")
        _init_state()
    ss.pa_last_active = time.time()

    embedder = _shared_embedder()
    _sidebar(embedder)
    _ingest(embedder)
    idx: core.SessionIndex = ss.pa_index

    if ss.pa_wipe_note:
        st.toast(ss.pa_wipe_note)
        ss.pa_wipe_note = ""

    page_header("Private AI Assistant", "Ask questions about your documents. Answers cite the source passages.")
    _status_line()

    tab_chat, tab_audit, tab_how = st.tabs(["Chat", "Sandbox and audit log", "How it works"])

    prompt = st.chat_input("Ask a question about your documents…")
    question = prompt or ss.pa_pending
    ss.pa_pending = None

    with tab_chat:
        if not idx.chunks and not ss.pa_messages:
            st.info("Pick a sample document pack, or upload files in the sidebar.")
            cols = st.columns(len(PACKS))
            for col, (k, p) in zip(cols, PACKS.items()):
                col.button(f"Load {p['short']}", key=f"pa_quick_{k}", on_click=_quick_load, args=(k,), width="stretch")
        for i, m in enumerate(ss.pa_messages):
            _render_message(m, i)

        starters = PACKS[ss.pa_loaded_pack]["starters"] if ss.pa_loaded_pack in PACKS else []
        if starters:
            st.markdown("<div class='pa-chipbar'>Suggested questions</div>", unsafe_allow_html=True)
            st.pills("Suggested questions", starters, key="pa_chip", on_change=_chip_clicked, label_visibility="collapsed")

        if question:
            ss.pa_messages.append({"role": "user", "content": question})
            _render_message(ss.pa_messages[-1], len(ss.pa_messages) - 1)
            with st.chat_message("assistant"):
                with st.spinner("Searching your documents…"):
                    reply = _answer(question)
            ss.pa_messages.append(reply)
            st.rerun()

    with tab_audit:
        _audit_tab()
    with tab_how:
        _how_tab()
