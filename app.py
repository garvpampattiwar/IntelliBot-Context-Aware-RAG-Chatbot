"""IntelliBot — Context-Aware RAG Chatbot (Streamlit Application).

Run with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.chunker import chunk_documents
from src.config import get_settings
from src.document_loader import (
    MAX_FILE_SIZE_BYTES,
    load_directory,
    load_uploaded_file,
)
from src.embeddings import create_embedding_provider
from src.evaluator import run_evaluation, save_evaluation_reports
from src.memory import SessionMemory
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore

st.set_page_config(
    page_title="IntelliBot — Context-Aware RAG Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Load external stylesheet (assets/styles.css)
# ---------------------------------------------------------------------------
CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Consistent Lucide-style inline SVG line icons (zero emojis)
ICONS = {
    "logo": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/><path d="M2 14h2"/><path d="M20 14h2"/><path d="M15 13v2"/><path d="M9 13v2"/></svg>',
    "database": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
    "upload": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "file": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>',
    "sliders": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/></svg>',
    "chat": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "check": '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "alert": '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/></svg>',
    "clock": '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "info": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="16" y2="12"/><line x1="12" x2="12.01" y1="8" y2="8"/></svg>',
}


@st.cache_resource(show_spinner="Loading embeddings and vector store...")
def init_backend():
    settings = get_settings()
    settings.ensure_directories()
    embedder = create_embedding_provider(settings)
    vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_provider=embedder,
    )
    pipeline = RAGPipeline(settings=settings, vector_store=vector_store)
    return settings, embedder, vector_store, pipeline


settings, embedder, vector_store, pipeline = init_backend()


def _init_session_state() -> None:
    if "sessions" not in st.session_state:
        default_id = str(uuid.uuid4())[:8]
        st.session_state.sessions = {
            default_id: {
                "title": "Session 1",
                "messages": [],
                "memory": SessionMemory(max_turns=settings.max_history_turns),
            }
        }
        st.session_state.active_session_id = default_id
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_eval_summary" not in st.session_state:
        st.session_state.last_eval_summary = None
    if "last_response_ms" not in st.session_state:
        st.session_state.last_response_ms = None
    if "sb_feedback" not in st.session_state:
        st.session_state.sb_feedback = []


def _get_active_session() -> dict:
    return st.session_state.sessions[st.session_state.active_session_id]


def _ingest_sample_docs() -> list[tuple[str, str]]:
    """Ingest sample PDFs with duplicate hash detection."""
    feedback: list[tuple[str, str]] = []
    existing_hashes = vector_store.existing_hashes()
    results = load_directory(settings.sample_docs_dir)
    new_docs = []
    added_files = 0
    skipped_dupes = 0

    for res in results:
        if not res.success:
            feedback.append(("error", f"{res.filename}: {res.error}"))
            continue
        if res.content_hash and res.content_hash in existing_hashes:
            skipped_dupes += 1
            continue
        existing_hashes.add(res.content_hash)
        new_docs.extend(res.documents)
        added_files += 1

    if new_docs:
        chunks = chunk_documents(
            new_docs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        added_chunks = vector_store.add_chunks(chunks)
        feedback.append(("success", f"Loaded {added_files} sample file(s) ({added_chunks} chunks)."))
    if skipped_dupes:
        feedback.append(("info", f"Skipped {skipped_dupes} sample file(s) already in the knowledge base."))
    if not results:
        feedback.append(("error", "No sample PDFs found in sample_docs/."))
    return feedback


def _ingest_uploaded_files(files) -> list[tuple[str, str]]:
    """Ingest uploaded PDF/TXT files with size, error, scanned, and duplicate guards."""
    feedback: list[tuple[str, str]] = []
    existing_hashes = vector_store.existing_hashes()
    new_docs = []
    added_files = 0

    for up in files:
        res = load_uploaded_file(up, up.name, max_bytes=MAX_FILE_SIZE_BYTES)
        if not res.success:
            feedback.append(("error", f"{res.filename}: {res.error}"))
            continue
        if res.content_hash and res.content_hash in existing_hashes:
            feedback.append(("warning", f"Duplicate skipped: '{res.filename}' is already indexed."))
            continue
        existing_hashes.add(res.content_hash)
        new_docs.extend(res.documents)
        added_files += 1

    if new_docs:
        chunks = chunk_documents(
            new_docs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        added_chunks = vector_store.add_chunks(chunks)
        feedback.append(("success", f"Indexed {added_files} file(s) ({added_chunks} chunks)."))
    return feedback


def _export_chat_markdown(session: dict) -> str:
    lines = [
        f"# IntelliBot Chat Export — {session['title']}",
        f"_Exported: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_",
        "",
    ]
    for msg in session["messages"]:
        role = "User" if msg["role"] == "user" else "IntelliBot"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        meta = msg.get("meta")
        if meta:
            lines.append(
                f"\n_Status: {'Fallback' if meta.get('fallback') else 'Grounded'} · "
                f"Response: {meta.get('total_ms', meta.get('retrieval_ms', 0)):.1f} ms · "
                f"Top Cosine: {meta.get('top_score', 0):.3f}_"
            )
        lines.append("")
    return "\n".join(lines)


def _export_chat_json(session: dict) -> str:
    payload = {
        "session": session["title"],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "messages": session["messages"],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _render_status_and_citations(meta: dict) -> None:
    is_fallback = bool(meta.get("fallback"))
    pill_cls = "pill-fallback" if is_fallback else "pill-grounded"
    pill_icon = ICONS["alert"] if is_fallback else ICONS["check"]
    pill_lbl = "No relevant context" if is_fallback else "Grounded"
    ret_ms = float(meta.get("retrieval_ms", 0.0))
    tot_ms = float(meta.get("total_ms", ret_ms))
    top_sc = float(meta.get("top_score", 0.0))

    st.markdown(
        f'<div class="msg-meta">'
        f'<span class="status-pill {pill_cls}">{pill_icon} {pill_lbl}</span>'
        f'<span class="status-pill pill-neutral">{ICONS["clock"]} {tot_ms:.0f} ms total ({ret_ms:.0f} ms retrieval)</span>'
        f'<span class="status-pill pill-neutral">Top score {top_sc:.3f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if meta.get("notice"):
        st.warning(meta["notice"])

    sources_list = meta.get("sources") or []
    if sources_list:
        chips_html = []
        for idx, src in enumerate(sources_list, start=1):
            safe_name = html.escape(str(src["source"]))
            safe_text = html.escape(str(src["text"]))
            page = src["page"]
            score = float(src["score"])
            chips_html.append(
                f'<details class="cite-chip">'
                f'<summary>{ICONS["file"]} {safe_name} · p.{page} '
                f'<span class="cite-score">{score:.3f}</span></summary>'
                f'<div class="cite-body"><strong>Source #{idx}:</strong> {safe_name} (Page {page}, Cosine {score:.3f})<br/><br/>{safe_text}</div>'
                f'</details>'
            )
        st.markdown(f'<div class="cite-row">{"".join(chips_html)}</div>', unsafe_allow_html=True)


def _detect_pdf_backend() -> str:
    try:
        import pymupdf  # noqa: F401
        return "PyMuPDF"
    except ImportError:
        try:
            import fitz  # noqa: F401
            return "PyMuPDF (fitz)"
        except ImportError:
            return "Stdlib PDF fallback"


_init_session_state()
sources = vector_store.list_sources()
total_chunks = vector_store.count()
active_session = _get_active_session()

# ---------------------------------------------------------------------------
# Sidebar — Navy Control Panel (zero top gap, WCAG AA buttons, collapsible settings)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand">
            <div class="sb-logo">{ICONS['logo']}</div>
            <div>
                <div class="sb-title">IntelliBot</div>
                <div class="sb-subtitle">Code A Nova</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sb-stats">
            <div class="sb-stat">
                <div class="sb-stat-val">{total_chunks}</div>
                <div class="sb-stat-lbl">Chunks</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-val">{len(sources)}</div>
                <div class="sb-stat-lbl">Documents</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="sb-section-label">{ICONS["upload"]} Upload Documents</div>',
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT (max 25 MB)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        if st.button("Ingest Files", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.session_state.sb_feedback = [("warning", "Select at least one PDF or TXT file.")]
            else:
                with st.spinner("Validating and indexing files..."):
                    st.session_state.sb_feedback = _ingest_uploaded_files(uploaded_files)
            st.rerun()
    with col_u2:
        if st.button("Load Samples", use_container_width=True):
            with st.spinner("Loading sample PDFs..."):
                st.session_state.sb_feedback = _ingest_sample_docs()
            st.rerun()

    for level, msg in st.session_state.sb_feedback:
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    # Document list
    st.markdown(
        f'<div class="sb-section-label">{ICONS["database"]} Knowledge Base</div>',
        unsafe_allow_html=True,
    )
    if sources:
        with st.expander(f"Manage Documents ({len(sources)})", expanded=False):
            for doc in sources:
                d1, d2 = st.columns([4, 1])
                d1.markdown(
                    f'<div class="sb-doc-name">{html.escape(str(doc["source"]))}</div>'
                    f'<div class="sb-doc-meta">{doc["pages"]} p · {doc["chunks"]} chunks</div>',
                    unsafe_allow_html=True,
                )
                if d2.button("Del", key=f"del_{doc['source']}", help=f"Remove {doc['source']}"):
                    vector_store.delete_source(str(doc["source"]))
                    st.session_state.sb_feedback = [("info", f"Removed '{doc['source']}'.")]
                    st.rerun()
            if st.button("Clear Knowledge Base", use_container_width=True):
                vector_store.clear()
                st.session_state.sb_feedback = [("info", "Knowledge base cleared.")]
                st.rerun()
    else:
        st.caption("No documents indexed yet.")

    # Collapsible Retrieval Settings
    with st.expander("Retrieval Settings", expanded=False):
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=settings.top_k)
        default_threshold = (
            min(float(settings.similarity_threshold), 0.14)
            if embedder.name.startswith("local-hash-")
            else float(settings.similarity_threshold)
        )
        sim_threshold = st.slider(
            "Min Similarity Score",
            min_value=0.05,
            max_value=0.80,
            value=default_threshold,
            step=0.01,
            help="Chunks below this cosine similarity score are filtered out.",
        )

    # Sessions & Export
    st.markdown(
        f'<div class="sb-section-label">{ICONS["chat"]} Sessions</div>',
        unsafe_allow_html=True,
    )
    session_ids = list(st.session_state.sessions.keys())
    selected_id = st.selectbox(
        "Active Session",
        options=session_ids,
        index=session_ids.index(st.session_state.active_session_id),
        label_visibility="collapsed",
        format_func=lambda sid: (
            f"{st.session_state.sessions[sid]['title']} "
            f"({len(st.session_state.sessions[sid]['memory'])} turns)"
        ),
    )
    st.session_state.active_session_id = selected_id
    active_session = _get_active_session()

    sc1, sc2 = st.columns(2)
    with sc1:
        if st.button("New Chat", use_container_width=True):
            new_id = str(uuid.uuid4())[:8]
            next_num = len(st.session_state.sessions) + 1
            st.session_state.sessions[new_id] = {
                "title": f"Session {next_num}",
                "messages": [],
                "memory": SessionMemory(max_turns=settings.max_history_turns),
            }
            st.session_state.active_session_id = new_id
            st.rerun()
    with sc2:
        if st.button("Clear Chat", use_container_width=True):
            active_session["messages"].clear()
            active_session["memory"].clear()
            st.session_state.last_response_ms = None
            st.rerun()

    if active_session["messages"]:
        ec1, ec2 = st.columns(2)
        with ec1:
            st.download_button(
                "Export MD",
                data=_export_chat_markdown(active_session),
                file_name=f"intellibot_{active_session['title'].lower().replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with ec2:
            st.download_button(
                "Export JSON",
                data=_export_chat_json(active_session),
                file_name=f"intellibot_{active_session['title'].lower().replace(' ', '_')}.json",
                mime="application/json",
                use_container_width=True,
            )

# ---------------------------------------------------------------------------
# Compact Header (keeps chat visible without scrolling)
# ---------------------------------------------------------------------------
kb_cls = "meta-pill-ready" if total_chunks > 0 else "meta-pill-empty"
kb_txt = f"{len(sources)} docs · {total_chunks} chunks" if total_chunks > 0 else "No docs loaded"
latency_txt = (
    f"Last: {st.session_state.last_response_ms:.0f} ms"
    if st.session_state.last_response_ms is not None
    else "No queries yet"
)

st.markdown(
    f"""
    <div class="app-header">
        <div>
            <h1 class="header-title">IntelliBot</h1>
            <p class="header-sub">Grounded answers with source citations</p>
        </div>
        <div class="header-meta">
            <span class="meta-pill {kb_cls}"><span class="status-dot"></span>{kb_txt}</span>
            <span class="meta-pill">{ICONS['clock']} {latency_txt}</span>
            <span class="meta-pill">{html.escape(pipeline.llm_backend_label)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_eval, tab_arch = st.tabs(["Chat", "Evaluation", "Architecture"])

# ---------------------------------------------------------------------------
# Tab 1: Chat
# ---------------------------------------------------------------------------
with tab_chat:
    if total_chunks == 0:
        st.info(
            "Knowledge base is empty. Upload PDF/TXT files (up to 25 MB) or click "
            "Load Samples in the sidebar to begin."
        )
    elif not active_session["messages"]:
        st.markdown(
            """
            <div class="empty-header">
                <p class="empty-title">Start a conversation with your documents</p>
                <p class="empty-sub">Choose a starter question below or enter your own query at the bottom.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        starters = [
            ("Leave Policy", "How many days of paid annual leave do employees receive?"),
            ("Remote Work", "What is the home office setup stipend for remote workers?"),
            ("IT Security", "How often must corporate passwords be rotated?"),
            ("Product SLA", "What is the IntelliCloud Enterprise SLA uptime?"),
            ("L&D Budget", "What is the annual learning and development budget?"),
            ("Scope Check", "Who won the 2022 FIFA World Cup?"),
        ]
        r1 = st.columns(3)
        for col, (cat, question) in zip(r1, starters[:3]):
            if col.button(f"{cat}\n{question}", use_container_width=True, key=f"st_{cat}"):
                st.session_state.pending_prompt = question
                st.rerun()
        r2 = st.columns(3)
        for col, (cat, question) in zip(r2, starters[3:]):
            if col.button(f"{cat}\n{question}", use_container_width=True, key=f"st_{cat}"):
                st.session_state.pending_prompt = question
                st.rerun()

    for msg in active_session["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_status_and_citations(msg["meta"])

    user_input = st.chat_input("Ask a question about your uploaded documents...")
    prompt_to_run = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if prompt_to_run:
        active_session["messages"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            token_stream, holder = pipeline.stream_query(
                question=prompt_to_run,
                memory=active_session["memory"],
                top_k=top_k,
                similarity_threshold=sim_threshold,
                token_delay=0.008,
            )
            with st.spinner("Searching documents..."):
                streamed_text = st.write_stream(token_stream)
            response = holder["response"]
            if response is not None:
                st.session_state.last_response_ms = response.total_ms
                serialized_sources = [
                    {
                        "source": c.metadata.get("source", "unknown"),
                        "page": c.metadata.get("page", 1),
                        "score": c.score,
                        "text": c.text,
                    }
                    for c in response.sources
                ]
                meta_payload = {
                    "fallback": response.fallback_triggered,
                    "retrieval_ms": response.retrieval_ms,
                    "total_ms": response.total_ms,
                    "top_score": response.top_score,
                    "notice": response.notice,
                    "sources": serialized_sources,
                }
                _render_status_and_citations(meta_payload)
                active_session["messages"].append(
                    {
                        "role": "assistant",
                        "content": response.answer or str(streamed_text),
                        "meta": meta_payload,
                    }
                )
        st.rerun()

# ---------------------------------------------------------------------------
# Tab 2: Evaluation (4 RAGAS metrics, 22 questions, transparent mode badge)
# ---------------------------------------------------------------------------
with tab_eval:
    ev1, ev2 = st.columns([3, 1])
    with ev1:
        st.subheader("RAGAS Evaluation")
        st.caption("22 benchmark questions: 16 grounded QA + 6 out-of-scope refusal checks.")
    with ev2:
        run_eval_btn = st.button("Run Benchmark", type="primary", use_container_width=True)

    if run_eval_btn:
        if total_chunks == 0:
            st.warning("Load documents first before running the evaluation benchmark.")
        else:
            with st.spinner("Running 22-question evaluation suite..."):
                summary = run_evaluation(pipeline)
                save_evaluation_reports(summary, settings.reports_dir)
                st.session_state.last_eval_summary = summary

    saved_json = Path(settings.reports_dir) / "ragas_evaluation_results.json"
    summary_data = None
    if st.session_state.last_eval_summary is not None:
        summary_data = asdict(st.session_state.last_eval_summary)
    elif saved_json.exists():
        summary_data = json.loads(saved_json.read_text(encoding="utf-8"))

    if summary_data:
        is_official = bool(summary_data.get("is_official_ragas", False))
        banner_cls = "mode-banner" if is_official else "mode-banner mode-banner-offline"
        st.markdown(
            f'<div class="{banner_cls}">{ICONS["info"]} '
            f'<span><strong>Mode:</strong> {html.escape(summary_data["mode"])} &bull; '
            f'<strong>Run:</strong> {html.escape(summary_data["timestamp_utc"])} &bull; '
            f'<strong>Cases:</strong> {summary_data["total_cases"]}</span></div>',
            unsafe_allow_html=True,
        )

        ctx_recall = float(summary_data.get("avg_context_recall", 0.0))
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-lbl">Faithfulness</div>
                    <div class="kpi-val">{summary_data['avg_faithfulness']:.2f}</div>
                    <div class="kpi-sub">Target ≥ 0.80</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Answer Relevancy</div>
                    <div class="kpi-val">{summary_data['avg_answer_relevancy']:.2f}</div>
                    <div class="kpi-sub">Target ≥ 0.70</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Context Precision</div>
                    <div class="kpi-val">{summary_data['avg_context_precision']:.2f}</div>
                    <div class="kpi-sub">Target ≥ 0.75</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Context Recall</div>
                    <div class="kpi-val">{ctx_recall:.2f}</div>
                    <div class="kpi-sub">Target ≥ 0.75</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Refusal Rate</div>
                    <div class="kpi-val">{summary_data['hallucination_refusal_rate'] * 100:.0f}%</div>
                    <div class="kpi-sub">{summary_data['hallucination_cases']} out-of-scope</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-lbl">Avg Retrieval</div>
                    <div class="kpi-val">{summary_data['avg_retrieval_ms']:.0f} ms</div>
                    <div class="kpi-sub">Pass {summary_data['pass_rate'] * 100:.0f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_q = go.Figure(
                data=[
                    go.Bar(
                        x=["Faithfulness", "Relevancy", "Precision", "Recall", "Refusal"],
                        y=[
                            summary_data["avg_faithfulness"] * 100,
                            summary_data["avg_answer_relevancy"] * 100,
                            summary_data["avg_context_precision"] * 100,
                            ctx_recall * 100,
                            summary_data["hallucination_refusal_rate"] * 100,
                        ],
                        marker_color="#2563EB",
                        text=[
                            f"{summary_data['avg_faithfulness'] * 100:.0f}%",
                            f"{summary_data['avg_answer_relevancy'] * 100:.0f}%",
                            f"{summary_data['avg_context_precision'] * 100:.0f}%",
                            f"{ctx_recall * 100:.0f}%",
                            f"{summary_data['hallucination_refusal_rate'] * 100:.0f}%",
                        ],
                        textposition="outside",
                    )
                ]
            )
            fig_q.update_layout(
                title="Evaluation Scores (%)",
                yaxis=dict(range=[0, 118], gridcolor="#E2E8F0"),
                height=280,
                margin=dict(l=16, r=16, t=44, b=28),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color="#0F172A"),
            )
            st.plotly_chart(fig_q, use_container_width=True)

        with ch2:
            lat_vals = [r["retrieval_ms"] for r in summary_data["results"]]
            q_labels = [f"Q{i + 1}" for i in range(len(lat_vals))]
            fig_l = go.Figure(
                data=[
                    go.Bar(
                        x=q_labels,
                        y=lat_vals,
                        marker_color="#0F172A",
                    )
                ]
            )
            fig_l.update_layout(
                title="Measured Retrieval Latency per Query (ms)",
                yaxis=dict(range=[0, max(lat_vals + [50]) * 1.25], gridcolor="#E2E8F0"),
                height=280,
                margin=dict(l=16, r=16, t=44, b=28),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color="#0F172A"),
            )
            st.plotly_chart(fig_l, use_container_width=True)

        df = pd.DataFrame(
            [
                {
                    "#": i + 1,
                    "Category": r["category"],
                    "Question": r["question"],
                    "Score": r["top_cosine_score"],
                    "Faithfulness": r["faithfulness"],
                    "Relevancy": r["answer_relevancy"],
                    "Precision": r["context_precision"],
                    "Recall": r.get("context_recall", 0.0),
                    "Latency (ms)": r["retrieval_ms"],
                    "Status": "PASS" if r["passed"] else "FAIL",
                }
                for i, r in enumerate(summary_data["results"])
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Click Run Benchmark to compute evaluation metrics on your active knowledge base.")

# ---------------------------------------------------------------------------
# Tab 3: Architecture (live dynamic pipeline details)
# ---------------------------------------------------------------------------
with tab_arch:
    pdf_backend = _detect_pdf_backend()
    mem_backend = active_session["memory"].backend_name
    st.subheader("Live RAG Pipeline Architecture")
    st.markdown(
        f"""
        <div class="arch-grid">
            <div class="arch-card">
                <div class="arch-step">Stage 01</div>
                <div class="arch-title">Ingestion</div>
                <p class="arch-desc">Parses PDF &amp; TXT (max 25 MB). Rejects empty, corrupt, encrypted, scanned-only, unsupported, and duplicate files safely.</p>
                <div class="arch-meta">Active: {html.escape(pdf_backend)}</div>
            </div>
            <div class="arch-card">
                <div class="arch-step">Stage 02</div>
                <div class="arch-title">Chunk &amp; Embed</div>
                <p class="arch-desc">Overlapping recursive text splitting with deterministic SHA-256 hash IDs for duplicate-free persistence.</p>
                <div class="arch-meta">{settings.chunk_size} chars / {settings.chunk_overlap} overlap · {html.escape(embedder.name)}</div>
            </div>
            <div class="arch-card">
                <div class="arch-step">Stage 03</div>
                <div class="arch-title">Retrieval</div>
                <p class="arch-desc">Persistent cosine similarity search using live Top-K and minimum similarity threshold controls from the sidebar.</p>
                <div class="arch-meta">{html.escape(vector_store.backend_name)}</div>
            </div>
            <div class="arch-card">
                <div class="arch-step">Stage 04</div>
                <div class="arch-title">Memory &amp; Generation</div>
                <p class="arch-desc">Multi-turn follow-up resolution, streamed output, inline citations, and post-generation grounding verification.</p>
                <div class="arch-meta">{html.escape(pipeline.llm_backend_label)} · {html.escape(mem_backend)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if sources:
        st.subheader(f"Indexed Documents ({len(sources)} files · {total_chunks} chunks)")
        st.dataframe(pd.DataFrame(sources), use_container_width=True, hide_index=True)
    else:
        st.info("No documents indexed yet. Upload PDF/TXT files or click Load Samples in the sidebar.")
