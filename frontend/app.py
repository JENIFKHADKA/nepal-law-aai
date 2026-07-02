# ============================================================
# frontend/app.py
# Advanced Streamlit UI for Nepal Legal Intelligence System
# ============================================================

import sys
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Page Config (MUST be first Streamlit call) ────────────
st.set_page_config(
    page_title="Nepal Legal Intelligence System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Nepal Legal Intelligence System — Advanced AI Legal Assistant",
    },
)

# ── Imports (after page config) ───────────────────────────
from backend.agents.orchestrator import LegalIntelligenceSystem
from backend.configs.settings import LAW_COLLECTIONS, llm_config
from backend.evaluation.evaluator import get_evaluator, QueryEvaluation
from backend.vectorstore.store import VectorStoreManager
from backend.embeddings.embedder import get_embedding_model
from backend.utils.helpers import (
    detect_language,
    format_grounding_badge,
    truncate_text,
    get_law_category_from_question,
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root Variables ── */
:root {
    --primary: #8B0000;
    --primary-light: #C41E3A;
    --primary-dark: #5C0000;
    --accent: #D4AF37;
    --accent-light: #F5D26B;
    --bg-dark: #0D0D0D;
    --bg-card: #141414;
    --bg-card2: #1A1A1A;
    --border: #2A2A2A;
    --text-primary: #F0ECE3;
    --text-secondary: #9A9080;
    --text-muted: #5A5048;
    --success: #2D6A4F;
    --warning: #D4A017;
    --danger: #8B0000;
    --radius: 12px;
    --shadow: 0 4px 24px rgba(0,0,0,0.4);
}

/* ── Base ── */
.stApp {
    background: var(--bg-dark) !important;
    font-family: 'DM Sans', sans-serif;
    color: var(--text-primary);
}

/* ── Hide default streamlit elements ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* ── App Header ── */
.app-header {
    background: linear-gradient(135deg, var(--primary-dark) 0%, var(--bg-card) 60%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--primary), var(--accent), var(--primary));
}
.app-header-icon {
    font-size: 2.5rem;
    filter: drop-shadow(0 0 12px rgba(212,175,55,0.5));
}
.app-header-text h1 {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    color: var(--text-primary);
    margin: 0;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.app-header-text p {
    color: var(--text-secondary);
    font-size: 0.8rem;
    margin: 0.2rem 0 0;
    font-weight: 300;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.header-badge {
    margin-left: auto;
    background: rgba(212,175,55,0.1);
    border: 1px solid rgba(212,175,55,0.3);
    border-radius: 999px;
    padding: 0.3rem 0.8rem;
    font-size: 0.7rem;
    color: var(--accent);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-weight: 500;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .sidebar-section-title {
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    font-weight: 500;
    padding: 0.5rem 0 0.3rem;
    margin-top: 1rem;
}

/* ── Law Category Cards ── */
.law-category-card {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    margin: 0.3rem 0;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.law-category-card:hover {
    border-color: var(--primary-light);
    background: rgba(139,0,0,0.1);
}
.law-category-card.active {
    border-color: var(--accent);
    background: rgba(212,175,55,0.08);
}
.law-category-card .icon { font-size: 1.1rem; }
.law-category-card .name {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--text-primary);
}
.law-category-card .desc {
    font-size: 0.7rem;
    color: var(--text-secondary);
}

/* ── Chat Area ── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 0.5rem 0;
}

/* ── Message Bubbles ── */
.message-user {
    background: rgba(139,0,0,0.15);
    border: 1px solid rgba(139,0,0,0.3);
    border-radius: 16px 16px 4px 16px;
    padding: 0.9rem 1.1rem;
    margin-left: 10%;
    color: var(--text-primary);
    font-size: 0.9rem;
    line-height: 1.6;
    position: relative;
}
.message-user::before {
    content: '👤';
    position: absolute;
    top: 0.6rem;
    right: -1.8rem;
    font-size: 1rem;
}

.message-assistant {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 16px 16px 16px 4px;
    padding: 1.1rem 1.3rem;
    margin-right: 5%;
    color: var(--text-primary);
    font-size: 0.9rem;
    line-height: 1.8;
    position: relative;
}
.message-assistant::before {
    content: '⚖️';
    position: absolute;
    top: 0.6rem;
    left: -1.8rem;
    font-size: 1rem;
}

.message-meta {
    font-size: 0.7rem;
    color: var(--text-muted);
    margin-top: 0.4rem;
    display: flex;
    gap: 0.8rem;
    align-items: center;
}

/* ── Confidence Badge ── */
.confidence-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 500;
}
.confidence-high { background: rgba(45,106,79,0.2); color: #52B788; border: 1px solid rgba(45,106,79,0.4); }
.confidence-medium { background: rgba(212,160,23,0.2); color: #E9C46A; border: 1px solid rgba(212,160,23,0.4); }
.confidence-low { background: rgba(139,0,0,0.2); color: #E07A5F; border: 1px solid rgba(139,0,0,0.4); }

/* ── Citation Pills ── */
.citation-pill {
    display: inline-block;
    background: rgba(212,175,55,0.1);
    border: 1px solid rgba(212,175,55,0.3);
    border-radius: 4px;
    padding: 0.1rem 0.5rem;
    font-size: 0.72rem;
    color: var(--accent);
    margin: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Source Card ── */
.source-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--primary-light);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.6;
}
.source-card .source-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.4rem;
}
.source-card .source-title {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--primary-light);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.source-card .source-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--text-muted);
}

/* ── Processing Steps ── */
.step-item {
    font-size: 0.78rem;
    color: var(--text-secondary);
    padding: 0.2rem 0;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── Input Area ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 0.75rem 1rem !important;
    transition: border-color 0.2s ease !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--primary-light) !important;
    box-shadow: 0 0 0 2px rgba(196,30,58,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--primary-dark)) !important;
    border: none !important;
    border-radius: var(--radius) !important;
    color: white !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--primary-light), var(--primary)) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(139,0,0,0.4) !important;
}

/* ── Select boxes & radio ── */
.stSelectbox > div > div,
.stRadio > div {
    background: var(--bg-card2) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-family: 'Playfair Display', serif !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-secondary) !important;
    font-size: 0.83rem !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-muted) !important;
    font-size: 0.83rem !important;
    padding: 0.5rem 1.2rem !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* ── Disclaimer ── */
.disclaimer-bar {
    background: rgba(139,0,0,0.08);
    border: 1px solid rgba(139,0,0,0.2);
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.75rem;
    color: var(--text-secondary);
    text-align: center;
    margin: 0.5rem 0;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-dark); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Dividers ── */
hr { border-color: var(--border) !important; opacity: 0.5; }

/* ── Sidebar select ── */
.sidebar-model-select .stSelectbox label { color: var(--text-secondary) !important; }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ────────────────────────────────────
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "messages": [],           # Chat history
        "law_category": "constitution",
        "language": "english",
        "selected_model": llm_config.model_name,
        "show_sources": True,
        "show_debug": False,
        "query_count": 0,
        "total_response_time": 0.0,
        "last_result": None,
        "system": None,           # LegalIntelligenceSystem instance
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── System Loader ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_legal_system():
    """Load the AI system (cached so it loads only once)."""
    return LegalIntelligenceSystem()


# ── Helper: Render Chat Message ───────────────────────────
def render_user_message(content: str, timestamp: str):
    st.markdown(f"""
    <div class="message-user">
        {content}
        <div class="message-meta">
            <span>{timestamp}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_assistant_message(
    content: str,
    timestamp: str,
    grounding_score: float,
    citations: list,
    response_time: float,
):
    # Determine confidence class
    if grounding_score >= 0.7:
        conf_class = "confidence-high"
        conf_text = f"🟢 {grounding_score:.0%} confident"
    elif grounding_score >= 0.4:
        conf_class = "confidence-medium"
        conf_text = f"🟡 {grounding_score:.0%} confident"
    else:
        conf_class = "confidence-low"
        conf_text = f"🔴 {grounding_score:.0%} confident"

    # Citation pills HTML
    citation_html = ""
    for cite in citations[:6]:
        citation_html += f'<span class="citation-pill">{cite}</span>'

    st.markdown(f"""
    <div class="message-assistant">
        {content.replace(chr(10), '<br>')}
        <div class="message-meta">
            <span class="confidence-badge {conf_class}">{conf_text}</span>
            <span>{timestamp}</span>
            <span>{response_time:.1f}s</span>
            {f'<div style="margin-top:0.4rem">{citation_html}</div>' if citation_html else ''}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Helper: Render Sources Panel ──────────────────────────
def render_sources(sources: list):
    """Render retrieved source documents."""
    if not sources:
        st.markdown(
            '<p style="color: var(--text-muted); font-size: 0.8rem;">No sources retrieved.</p>',
            unsafe_allow_html=True,
        )
        return

    for i, source in enumerate(sources, 1):
        score = source.get("rerank_score", 0.0)
        article = source.get("article_reference", "N/A")
        page = source.get("page_number", "?")
        src_doc = source.get("source_document", "Unknown")
        chapter = source.get("chapter", "N/A")
        content = source.get("content", "")

        with st.expander(
            f"📄 Source {i} — {src_doc} | Page {page} | {article}",
            expanded=(i == 1),
        ):
            st.markdown(f"""
            <div class="source-card">
                <div class="source-header">
                    <span class="source-title">{src_doc}</span>
                    <span class="source-score">Score: {score:.3f}</span>
                </div>
                <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.5rem;">
                    <span class="citation-pill">Page {page}</span>
                    <span class="citation-pill">{article}</span>
                    <span class="citation-pill">{chapter}</span>
                </div>
                <div style="color: var(--text-secondary); font-size: 0.82rem; line-height: 1.7;">
                    {truncate_text(content, 80)}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ── Helper: Retrieval Visualization ──────────────────────
def render_retrieval_chart(sources: list):
    """Plot retrieval scores as a bar chart."""
    if not sources:
        return

    labels = [f"Source {s['rank']}" for s in sources]
    scores = [s.get("rerank_score", 0.0) for s in sources]

    fig = go.Figure(go.Bar(
        x=labels,
        y=scores,
        marker=dict(
            color=scores,
            colorscale=[[0, "#5C0000"], [0.5, "#C41E3A"], [1, "#D4AF37"]],
            showscale=False,
        ),
        text=[f"{s:.3f}" for s in scores],
        textposition="outside",
        textfont=dict(color="#9A9080", size=11),
    ))

    fig.update_layout(
        title=dict(text="Retrieval Relevance Scores", font=dict(color="#F0ECE3", size=13)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9A9080", family="DM Sans"),
        xaxis=dict(gridcolor="#2A2A2A", color="#9A9080"),
        yaxis=dict(gridcolor="#2A2A2A", color="#9A9080", title="Score"),
        margin=dict(t=40, b=20, l=20, r=20),
        height=220,
    )

    st.plotly_chart(fig, use_container_width=True)


# ── Main App ──────────────────────────────────────────────
def main():
    init_session_state()

    # Load system
    legal_system = load_legal_system()

    # ══ SIDEBAR ══════════════════════════════════════════
    with st.sidebar:
        # Logo
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 0.5rem;">
            <div style="font-size:2.5rem; filter: drop-shadow(0 0 10px rgba(212,175,55,0.4));">⚖️</div>
            <div style="font-family: 'Playfair Display', serif; font-size:1.1rem; color: #F0ECE3; font-weight:700;">
                NepLaw AI
            </div>
            <div style="font-size:0.65rem; color:#5A5048; letter-spacing:0.15em; text-transform:uppercase; margin-top:0.2rem;">
                Legal Intelligence System
            </div>
        </div>
        <hr>
        """, unsafe_allow_html=True)

        # ── Law Category Selection ──
        st.markdown('<div class="sidebar-section-title">📚 Law Category</div>', unsafe_allow_html=True)

        for key, config in LAW_COLLECTIONS.items():
            is_active = st.session_state.law_category == key
            if st.button(
                f"{config['icon']} {config['display_name']}",
                key=f"cat_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.law_category = key
                st.rerun()

        # ── Language ──
        st.markdown('<div class="sidebar-section-title">🌐 Language</div>', unsafe_allow_html=True)
        st.session_state.language = st.radio(
            "Response language",
            options=["english", "nepali"],
            format_func=lambda x: "🇬🇧 English" if x == "english" else "🇳🇵 Nepali",
            index=0 if st.session_state.language == "english" else 1,
            label_visibility="collapsed",
        )

        # ── Model ──
        st.markdown('<div class="sidebar-section-title">🤖 AI Model</div>', unsafe_allow_html=True)
        st.session_state.selected_model = st.selectbox(
            "Model",
            options=llm_config.supported_models,
            index=llm_config.supported_models.index(st.session_state.selected_model)
            if st.session_state.selected_model in llm_config.supported_models else 0,
            label_visibility="collapsed",
        )
        # Update model name if changed
        llm_config.model_name = st.session_state.selected_model

        # ── Options ──
        st.markdown('<div class="sidebar-section-title">⚙️ Options</div>', unsafe_allow_html=True)
        st.session_state.show_sources = st.toggle("Show Sources", value=True)
        st.session_state.show_debug = st.toggle("Debug Mode", value=False)

        # ── Session Stats ──
        st.markdown('<div class="sidebar-section-title">📊 Session Stats</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries", st.session_state.query_count)
        with col2:
            avg_time = (
                st.session_state.total_response_time / max(st.session_state.query_count, 1)
            )
            st.metric("Avg Time", f"{avg_time:.1f}s")

        # ── Clear Chat ──
        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_result = None
            st.rerun()

        # Disclaimer
        st.markdown("""
        <div style="font-size:0.65rem; color:#5A5048; text-align:center; padding:0.5rem; margin-top:0.5rem;">
            ⚠️ AI-generated legal information only.<br>Not professional legal advice.
        </div>
        """, unsafe_allow_html=True)

    # ══ MAIN CONTENT ═════════════════════════════════════

    # ── Header ──
    cat_config = LAW_COLLECTIONS[st.session_state.law_category]
    st.markdown(f"""
    <div class="app-header">
        <div class="app-header-icon">⚖️</div>
        <div class="app-header-text">
            <h1>Nepal Legal Intelligence System</h1>
            <p>Advanced AI · Multi-Agent RAG · Hybrid Retrieval · Local LLM</p>
        </div>
        <div class="header-badge">
            {cat_config['icon']} {cat_config['display_name']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──
    tab_chat, tab_sources, tab_eval, tab_about = st.tabs([
        "💬 Chat", "📄 Sources & Debug", "📊 Evaluation", "ℹ️ About"
    ])

    # ══════════════════════════════════════════════════════
    # TAB 1: CHAT
    # ══════════════════════════════════════════════════════
    with tab_chat:
        # Disclaimer
        st.markdown("""
        <div class="disclaimer-bar">
            ⚠️ This system provides AI-generated legal information only. Always consult a qualified legal professional for advice.
        </div>
        """, unsafe_allow_html=True)

        # Welcome message
        if not st.session_state.messages:
            st.markdown(f"""
            <div style="text-align:center; padding: 2rem 1rem; color: var(--text-muted);">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">
                    {cat_config['icon']}
                </div>
                <div style="font-family: 'Playfair Display', serif; font-size: 1.1rem; color: var(--text-secondary); margin-bottom: 0.3rem;">
                    Ask me about {cat_config['display_name']}
                </div>
                <div style="font-size: 0.8rem; color: var(--text-muted);">
                    {cat_config['description']}
                </div>
                <div style="margin-top: 1.5rem; display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center;">
                    <span style="background: var(--bg-card2); border: 1px solid var(--border); border-radius: 20px; padding: 0.3rem 0.8rem; font-size: 0.78rem; color: var(--text-secondary);">
                        What are fundamental rights?
                    </span>
                    <span style="background: var(--bg-card2); border: 1px solid var(--border); border-radius: 20px; padding: 0.3rem 0.8rem; font-size: 0.78rem; color: var(--text-secondary);">
                        What powers does the President have?
                    </span>
                    <span style="background: var(--bg-card2); border: 1px solid var(--border); border-radius: 20px; padding: 0.3rem 0.8rem; font-size: 0.78rem; color: var(--text-secondary);">
                        Can citizens freely express opinions?
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Render chat history
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                render_user_message(msg["content"], msg.get("timestamp", ""))
            else:
                render_assistant_message(
                    content=msg["content"],
                    timestamp=msg.get("timestamp", ""),
                    grounding_score=msg.get("grounding_score", 0.7),
                    citations=msg.get("citations", []),
                    response_time=msg.get("response_time", 0.0),
                )

        # ── Query Input ──
        st.markdown("<br>", unsafe_allow_html=True)
        col_input, col_btn = st.columns([5, 1])

        with col_input:
            question = st.text_input(
                "Ask your legal question",
                placeholder=f"Ask about {cat_config['display_name']}...",
                key="query_input",
                label_visibility="collapsed",
            )

        with col_btn:
            ask_clicked = st.button("Ask ⚖️", use_container_width=True, type="primary")

        # Auto-detect language toggle
        auto_detect = st.checkbox(
            "Auto-detect language from question",
            value=True,
            help="Automatically detect if your question is in Nepali or English",
        )

        # ── Process Query ──
        if ask_clicked and question.strip():
            # Detect language
            language = st.session_state.language
            if auto_detect:
                detected = detect_language(question)
                if detected != language:
                    language = detected
                    st.info(f"Detected language: **{language}**")

            # Add user message
            timestamp = datetime.now().strftime("%H:%M")
            st.session_state.messages.append({
                "role": "user",
                "content": question,
                "timestamp": timestamp,
            })

            # Build chat history for context
            chat_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]  # Exclude current
            ]

            # Process with progress
            with st.spinner(""):
                progress_container = st.empty()
                progress_container.markdown("""
                <div style="background: var(--bg-card2); border: 1px solid var(--border);
                            border-radius: 12px; padding: 1rem; margin: 0.5rem 0;">
                    <div style="font-size: 0.82rem; color: var(--text-secondary);">
                        ⚙️ Running multi-agent pipeline...
                    </div>
                </div>
                """, unsafe_allow_html=True)

                start_time = time.time()

                result = legal_system.query(
                    question=question,
                    law_category=st.session_state.law_category,
                    chat_history=chat_history,
                    language=language,
                )

                elapsed = time.time() - start_time
                progress_container.empty()

            # Update stats
            st.session_state.query_count += 1
            st.session_state.total_response_time += elapsed
            st.session_state.last_result = result

            # Record evaluation
            evaluator = get_evaluator()
            evaluator.record(QueryEvaluation(
                query=question,
                answer=result.get("final_answer", ""),
                num_sources=len(result.get("sources", [])),
                citations_found=result.get("citations", []),
                grounding_score=result.get("grounding_score", 0.0),
                hallucination_detected=result.get("hallucination_detected", False),
                retrieval_time_ms=0.0,
                generation_time_ms=0.0,
                total_time_ms=elapsed * 1000,
            ))

            # Add assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": result.get("final_answer", "No answer generated."),
                "timestamp": datetime.now().strftime("%H:%M"),
                "grounding_score": result.get("grounding_score", 0.0),
                "citations": result.get("citations", []),
                "response_time": elapsed,
            })

            st.rerun()

    # ══════════════════════════════════════════════════════
    # TAB 2: SOURCES & DEBUG
    # ══════════════════════════════════════════════════════
    with tab_sources:
        result = st.session_state.last_result

        if result is None:
            st.markdown("""
            <div style="text-align:center; color: var(--text-muted); padding: 2rem;">
                Ask a question in the Chat tab to see retrieved sources here.
            </div>
            """, unsafe_allow_html=True)
        else:
            col_s1, col_s2 = st.columns([3, 2])

            with col_s1:
                st.markdown("#### 📄 Retrieved Legal Sources")
                render_sources(result.get("sources", []))

            with col_s2:
                st.markdown("#### 📊 Retrieval Analysis")
                render_retrieval_chart(result.get("sources", []))

                # Citations
                citations = result.get("citations", [])
                if citations:
                    st.markdown("**📎 Legal Citations Found**")
                    citation_html = "".join(
                        f'<span class="citation-pill">{c}</span>'
                        for c in citations
                    )
                    st.markdown(citation_html, unsafe_allow_html=True)

                # Debug info
                if st.session_state.show_debug:
                    st.markdown("**🔧 Debug Info**")
                    st.markdown(f"""
                    <div style="font-family: 'JetBrains Mono', monospace; font-size:0.75rem;
                                color: var(--text-secondary); background: var(--bg-card);
                                padding: 0.8rem; border-radius: 8px; border: 1px solid var(--border);">
                        Rewritten Query:<br>
                        <span style="color: var(--accent);">{result.get('rewritten_query', 'N/A')}</span>
                        <br><br>
                        Grounding Score: {result.get('grounding_score', 0):.3f}<br>
                        Hallucination: {result.get('hallucination_detected', False)}<br>
                        Sources: {len(result.get('sources', []))}<br>
                    </div>
                    """, unsafe_allow_html=True)

                    # Processing steps
                    steps = result.get("processing_steps", [])
                    if steps:
                        st.markdown("**⚙️ Agent Pipeline**")
                        for step in steps:
                            st.markdown(
                                f'<div class="step-item">✓ {step}</div>',
                                unsafe_allow_html=True,
                            )

    # ══════════════════════════════════════════════════════
    # TAB 3: EVALUATION DASHBOARD
    # ══════════════════════════════════════════════════════
    with tab_eval:
        st.markdown("#### 📊 System Evaluation Dashboard")

        evaluator = get_evaluator()
        summary = evaluator.compute_summary()

        if "error" in summary:
            st.info("No queries evaluated yet. Ask some questions to see metrics.")
        else:
            # Metrics row
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Total Queries", summary.get("total_queries", 0))
            with col2:
                grounding = summary.get("average_grounding_score", 0)
                st.metric("Avg Grounding", f"{grounding:.0%}")
            with col3:
                hall_rate = summary.get("hallucination_rate", 0)
                st.metric("Hallucination Rate", f"{hall_rate:.0%}")
            with col4:
                avg_sources = summary.get("average_sources_retrieved", 0)
                st.metric("Avg Sources", f"{avg_sources:.1f}")
            with col5:
                avg_time = summary.get("average_total_time_ms", 0)
                st.metric("Avg Time", f"{avg_time/1000:.1f}s")

            st.markdown("---")

            # Grounding distribution chart
            col_c1, col_c2 = st.columns(2)

            with col_c1:
                dist = evaluator.get_grounding_distribution()
                if dist:
                    fig = go.Figure(go.Pie(
                        labels=list(dist.keys()),
                        values=list(dist.values()),
                        hole=0.5,
                        marker_colors=["#52B788", "#E9C46A", "#E07A5F", "#8B0000"],
                    ))
                    fig.update_layout(
                        title="Grounding Score Distribution",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#9A9080"),
                        margin=dict(t=40, b=20, l=20, r=20),
                        height=250,
                        showlegend=True,
                        legend=dict(font=dict(size=10, color="#9A9080")),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with col_c2:
                # Per-query grounding scores over time
                evals = evaluator.evaluations
                if evals:
                    scores = [e.grounding_score for e in evals]
                    fig = go.Figure(go.Scatter(
                        y=scores,
                        mode="lines+markers",
                        line=dict(color="#C41E3A", width=2),
                        marker=dict(color="#D4AF37", size=6),
                        fill="tozeroy",
                        fillcolor="rgba(139,0,0,0.1)",
                    ))
                    fig.update_layout(
                        title="Grounding Score Over Queries",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#9A9080"),
                        xaxis=dict(gridcolor="#2A2A2A", title="Query #"),
                        yaxis=dict(gridcolor="#2A2A2A", title="Score", range=[0, 1]),
                        margin=dict(t=40, b=20, l=20, r=20),
                        height=250,
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # Export button
            if st.button("📥 Export Evaluation Data (JSON)"):
                path = evaluator.export_to_json()
                st.success(f"Exported to: `{path}`")

    # ══════════════════════════════════════════════════════
    # TAB 4: ABOUT
    # ══════════════════════════════════════════════════════
    with tab_about:
        col_a1, col_a2 = st.columns([3, 2])

        with col_a1:
            st.markdown("""
            #### 🏛️ Nepal Legal Intelligence System

            An advanced, fully-local AI-powered legal assistant for Nepal's legal framework.
            Built as an undergraduate final project demonstrating cutting-edge AI engineering.

            ---

            #### 🔬 Technical Architecture

            **Multi-Agent Pipeline (LangGraph)**
            1. **Query Rewriter** — Expands vague queries into precise legal search terms
            2. **Hybrid Retriever** — Combines dense vector + BM25 keyword search
            3. **Citation Extractor** — Identifies article and section references
            4. **Answer Generator** — Generates grounded responses using local LLM
            5. **Safety Validator** — Checks for hallucinations and grounding quality
            6. **Response Composer** — Assembles final structured response

            **Retrieval Pipeline**
            - Dense vector search (ChromaDB + sentence-transformers)
            - BM25 keyword matching (rank-bm25)
            - Reciprocal Rank Fusion (RRF) for combining results
            - Cross-encoder reranking (ms-marco)

            **Document Processing**
            - Article-aware chunking (preserves legal article boundaries)
            - Rich metadata extraction (article numbers, chapters, pages)
            - Duplicate chunk removal
            - Unicode normalization

            ---

            #### 📚 Supported Laws
            """)

            for key, config in LAW_COLLECTIONS.items():
                st.markdown(
                    f"- {config['icon']} **{config['display_name']}** — {config['description']}"
                )

        with col_a2:
            st.markdown("#### ⚙️ System Configuration")

            # Collection stats
            try:
                embeddings = get_embedding_model()
                store = VectorStoreManager()
                stats = store.get_all_stats(embeddings)

                for cat_key, stat in stats.items():
                    cat = LAW_COLLECTIONS[cat_key]
                    status = "✅ Ready" if stat["status"] == "ready" else "⚠️ Not indexed"
                    count = stat.get("document_count", 0)
                    st.markdown(f"""
                    <div style="background: var(--bg-card2); border: 1px solid var(--border);
                                border-radius: 8px; padding: 0.7rem; margin: 0.3rem 0;">
                        <div style="font-size: 0.8rem; color: var(--text-primary); font-weight: 500;">
                            {cat['icon']} {cat['display_name']}
                        </div>
                        <div style="font-size: 0.72rem; color: var(--text-secondary);">
                            {status} · {count:,} vectors
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            except Exception:
                st.warning("Could not load collection stats.")

            st.markdown(f"""
            <div style="margin-top: 1rem; background: var(--bg-card2); border: 1px solid var(--border);
                        border-radius: 8px; padding: 0.8rem; font-size: 0.78rem; color: var(--text-secondary);">
                <b style="color: var(--text-primary);">Current Model</b><br>
                {llm_config.model_name}<br><br>
                <b style="color: var(--text-primary);">Embedding Model</b><br>
                paraphrase-multilingual-MiniLM-L12-v2<br><br>
                <b style="color: var(--text-primary);">Reranker</b><br>
                cross-encoder/ms-marco-MiniLM-L-6-v2<br><br>
                <b style="color: var(--text-primary);">Vector DB</b><br>
                ChromaDB (local)<br><br>
                <b style="color: var(--text-primary);">Agent Framework</b><br>
                LangGraph
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
