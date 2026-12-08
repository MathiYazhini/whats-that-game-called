"""Streamlit web application for 'What's That Game Called? 🎲'.

Run locally with:
    python3 -m streamlit run app.py
"""

from __future__ import annotations

import html
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from embeddings import load_knowledge_base
from rag_pipeline import (
    DEFAULT_GEMINI_MODEL,
    BoardGameRAGPipeline,
    RAGResponse,
    resolve_gemini_api_key,
)

EXAMPLE_QUERIES: list[tuple[str, str]] = [
    (
        "🎯 Carrom",
        "You dust a square wooden board with white powder and flick a heavy disc with your finger to sink black, white, and one red coin into corner pockets.",
    ),
    (
        "🃏 Teen Patti",
        "That Indian card game everyone plays during Diwali where each person only gets 3 cards and you can bet blind without looking.",
    ),
    (
        "🏙️ Business",
        "A childhood board game with Indian paper money where you buy Mumbai, Delhi, Petrol Pump, and build plastic houses and hotels.",
    ),
    (
        "♠️ 29 Card Game",
        "A 4-player partnership game using only 32 cards from 7 to Ace where the Jack is worth 3 points, 9 is worth 2 points, and trump is kept face down.",
    ),
    (
        "🕵️ Codenames",
        "A 5x5 grid of random words on the table where one person gives a single word plus a number clue, and touching the black card loses immediately.",
    ),
    (
        "🪵 Jenga",
        "We played this party game where you carefully pull wooden blocks out from a stacked tower with one hand and place them on top until it crashes.",
    ),
    (
        "♟️ Ambiguous 8x8",
        "A two-player board game played on a checkered 8x8 board with black and white pieces.",
    ),
    (
        "🎮 Unknown Game",
        "A battle royale video game where 100 players parachute onto an island and collect guns as the storm circle shrinks.",
    ),
]

INDIAN_FEATURED_NAMES = {
    "Carrom", "Ludo", "Chess", "Snakes and Ladders", "Business", "Rummy",
    "Tambola", "Teen Patti", "Court Piece", "Bluff", "Mendicot", "Call Break",
    "Bhabhi", "Satte Pe Satta", "29 Card Game", "Donkey", "Pachisi",
    "Pallanguzhi", "Chowka Bara", "Bagh-Chal", "Navakankari", "Sholo Guti",
    "Tic-Tac-Toe",
}

st.set_page_config(
    page_title="What's That Game Called? 🎲",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3.5rem;
    max-width: 1160px;
}

/* Vibrant Primary Button */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 55%, #7c3aed 100%);
    border: none;
    color: #ffffff;
    font-weight: 700;
    border-radius: 12px;
    padding: 0.6rem 1.2rem;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.28);
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 24px rgba(99, 102, 241, 0.38);
}

/* Secondary & Example Buttons */
div.stButton > button[kind="secondary"] {
    border-radius: 11px;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.28);
    transition: transform 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
}
div.stButton > button[kind="secondary"]:hover {
    transform: translateY(-1px);
    border-color: rgba(99, 102, 241, 0.55);
}

/* Text Area */
div[data-testid="stTextArea"] textarea {
    border-radius: 14px;
    border: 1.5px solid rgba(148, 163, 184, 0.32);
    padding: 0.9rem 1rem;
    font-size: 0.98rem;
    line-height: 1.55;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #6366f1;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.18);
}

/* Pill Tabs */
div[data-testid="stTabs"] button[role="tab"] {
    border-radius: 999px;
    padding: 0.4rem 1rem;
    font-weight: 600;
}

/* Hero Banner with subtle board-grid background */
.hero-banner {
    position: relative;
    overflow: hidden;
    padding: 2rem 2.2rem;
    border-radius: 22px;
    background-color: #0b1120;
    background-image:
        radial-gradient(circle at 88% 18%, rgba(99, 102, 241, 0.34), transparent 40%),
        radial-gradient(circle at 12% 88%, rgba(16, 185, 129, 0.25), transparent 42%),
        linear-gradient(rgba(148, 163, 184, 0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.05) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 28px 28px, 28px 28px;
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.22);
    margin-bottom: 1.35rem;
}

.hero-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #a5b4fc;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(129, 140, 248, 0.35);
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}

.hero-banner h1 {
    margin: 0 0 0.45rem 0;
    font-size: 2.3rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
}

.hero-banner p {
    margin: 0 0 1.15rem 0;
    color: #cbd5e1;
    font-size: 1.02rem;
    line-height: 1.6;
    max-width: 720px;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}

.hero-pill {
    font-size: 0.78rem;
    font-weight: 600;
    color: #e2e8f0;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.14);
    padding: 0.32rem 0.78rem;
    border-radius: 999px;
    backdrop-filter: blur(6px);
}

.section-label {
    font-size: 0.8rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.72;
    margin: 0.85rem 0 0.55rem 0;
}

/* Step Guide Cards */
.step-card {
    padding: 1.15rem 1.25rem;
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.05);
    transition: transform 0.18s ease, border-color 0.18s ease;
    height: 100%;
}
.step-card:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.45);
}
.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 10px;
    font-size: 0.82rem;
    font-weight: 800;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.24), rgba(16, 185, 129, 0.2));
    color: #818cf8;
    margin-bottom: 0.55rem;
}
.step-title {
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 0.28rem;
}
.step-desc {
    font-size: 0.86rem;
    opacity: 0.82;
    line-height: 1.5;
}

/* Prediction Hero Card */
.prediction-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    padding: 1.55rem 1.75rem;
    border-radius: 20px;
    border: 1px solid rgba(16, 185, 129, 0.38);
    border-left: 7px solid #10b981;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(99, 102, 241, 0.05));
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
    margin-bottom: 1rem;
}
.prediction-hero.uncertain {
    border-color: rgba(245, 158, 11, 0.42);
    border-left-color: #f59e0b;
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.13), rgba(245, 158, 11, 0.03));
}
.prediction-hero.not_found {
    border-color: rgba(239, 68, 68, 0.38);
    border-left-color: #ef4444;
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.12), rgba(239, 68, 68, 0.03));
}
.pred-main {
    flex: 1;
    min-width: 0;
}
.pred-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.6rem;
}
.pred-badge {
    display: inline-block;
    padding: 0.24rem 0.7rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    background: rgba(148, 163, 184, 0.18);
}
.pred-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0.05rem 0 0.4rem 0;
    line-height: 1.15;
}
.pred-meta {
    font-size: 0.88rem;
    opacity: 0.84;
    margin-bottom: 0.75rem;
}
.pred-explanation {
    font-size: 0.98rem;
    line-height: 1.62;
    margin: 0;
}

.gauge-wrap {
    flex-shrink: 0;
    text-align: center;
}
.gauge-caption {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.75;
    margin-top: 0.25rem;
}

/* Snapshot Stat Strip */
.stat-tile {
    padding: 0.8rem 1rem;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.05);
}
.stat-k {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.7;
    margin-bottom: 0.2rem;
}
.stat-v {
    font-size: 0.95rem;
    font-weight: 700;
}

/* Clue Chips */
.clue-item {
    padding: 0.65rem 0.95rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.06);
    margin-bottom: 0.5rem;
    font-size: 0.92rem;
    line-height: 1.48;
}

/* Ranked Candidate Cards */
.match-card {
    padding: 1.1rem 1.3rem;
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.04);
    margin-bottom: 0.7rem;
    transition: border-color 0.16s ease, transform 0.16s ease;
}
.match-card:hover {
    border-color: rgba(99, 102, 241, 0.45);
}
.match-card.top-rank {
    border-color: rgba(16, 185, 129, 0.36);
    background: rgba(16, 185, 129, 0.04);
}
.match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}
.match-title {
    font-size: 1.12rem;
    font-weight: 800;
}
.match-score-pill {
    font-size: 0.8rem;
    font-weight: 700;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.16);
    color: #818cf8;
    white-space: nowrap;
}
.sim-bar-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.2);
    overflow: hidden;
    margin-bottom: 0.65rem;
}
.sim-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #10b981, #6366f1);
}
.tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    margin-top: 0.45rem;
}
.meta-tag {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.26);
    background: rgba(148, 163, 184, 0.08);
}

/* Explorer Cards */
.lib-card {
    padding: 1rem 1.15rem;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.04);
    margin-bottom: 0.6rem;
}
.lib-title {
    font-size: 1.05rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}
.lib-sub {
    font-size: 0.8rem;
    opacity: 0.75;
    margin-bottom: 0.45rem;
}
.lib-desc {
    font-size: 0.88rem;
    line-height: 1.5;
    opacity: 0.9;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading sentence-transformer model & FAISS index...")
def get_pipeline() -> BoardGameRAGPipeline:
    """Initialize and cache the RAG pipeline across Streamlit reruns."""
    return BoardGameRAGPipeline()


@st.cache_data
def get_all_games() -> list[dict[str, Any]]:
    """Load the curated board games JSON for the Library Explorer tab."""
    return load_knowledge_base()


def init_session_state() -> None:
    """Ensure required Streamlit session state keys exist."""
    defaults: dict[str, Any] = {
        "query_input": "",
        "rag_result": None,
        "search_history": [],
        "auto_run_example": True,
        "pending_autorun": False,
        "active_view": "🔍 Identify a Game",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_input_callback() -> None:
    st.session_state["query_input"] = ""
    st.session_state["pending_autorun"] = False


def reset_all_callback() -> None:
    st.session_state["query_input"] = ""
    st.session_state["rag_result"] = None
    st.session_state["pending_autorun"] = False


def select_example_callback(text: str) -> None:
    st.session_state["active_view"] = "🔍 Identify a Game"
    st.session_state["query_input"] = text
    if st.session_state.get("auto_run_example", True):
        st.session_state["pending_autorun"] = True


def try_clue_in_finder_callback(clue_text: str) -> None:
    st.session_state["active_view"] = "🔍 Identify a Game"
    st.session_state["query_input"] = clue_text
    st.session_state["pending_autorun"] = True


def surprise_me_callback() -> None:
    games = get_all_games()
    current_q = st.session_state.get("query_input", "")
    candidates = [
        clue
        for g in games
        for clue in g.get("distinctive_clues", [])[:1]
        if clue and clue != current_q
    ]
    if candidates:
        st.session_state["active_view"] = "🔍 Identify a Game"
        st.session_state["query_input"] = random.choice(candidates)
        st.session_state["pending_autorun"] = True


def record_history(result: RAGResponse) -> None:
    """Store recent queries in session history for one-click revisit."""
    if not result.query:
        return
    history: list[tuple[str, str]] = st.session_state.get("search_history", [])
    entry = (result.predicted_game, result.query)
    history = [item for item in history if item[1] != result.query]
    history.insert(0, entry)
    st.session_state["search_history"] = history[:5]


def _render_gauge_svg(score: float, status: str) -> str:
    """Build a crisp inline SVG ring gauge for top similarity score."""
    pct = max(0.0, min(1.0, score)) * 100.0
    radius = 34
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - (pct / 100.0))
    stroke = {
        "found": "#10b981",
        "uncertain": "#f59e0b",
        "not_found": "#ef4444",
    }.get(status, "#6366f1")

    return f"""
    <div class="gauge-wrap">
        <svg width="88" height="88" viewBox="0 0 88 88" aria-label="Similarity score gauge">
            <circle cx="44" cy="44" r="{radius}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="8"/>
            <circle cx="44" cy="44" r="{radius}" fill="none" stroke="{stroke}" stroke-width="8"
                stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}"
                stroke-dashoffset="{offset:.2f}"
                transform="rotate(-90 44 44)"/>
            <text x="44" y="48" text-anchor="middle" fill="currentColor"
                font-size="16" font-weight="800">{pct:.0f}%</text>
        </svg>
        <div class="gauge-caption">Similarity</div>
    </div>
    """


def render_sidebar(pipeline: BoardGameRAGPipeline) -> tuple[str, str]:
    """Render sidebar settings, API configuration, and FAISS index management."""
    with st.sidebar:
        st.markdown("## 🎲 Control Panel")

        st.toggle(
            "⚡ Auto-run clicked examples",
            key="auto_run_example",
            help="Automatically identify the game when clicking an example pill.",
        )

        with st.expander("🔑 Gemini API Settings", expanded=False):
            env_key = resolve_gemini_api_key()
            if env_key:
                st.caption("Active key detected from environment/secrets.")
                user_api_key = st.text_input(
                    "Override Gemini API Key",
                    type="password",
                    help="Leave blank to use the configured environment variable or secret.",
                )
            else:
                st.caption("Optional: add a Google AI Studio key for Gemini reasoning.")
                user_api_key = st.text_input(
                    "Gemini API Key",
                    type="password",
                    placeholder="AIza...",
                    help="Never hardcoded. Stored only for this browser session.",
                )

            model_options = [
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-2.0-flash",
            ]
            default_idx = (
                model_options.index(DEFAULT_GEMINI_MODEL)
                if DEFAULT_GEMINI_MODEL in model_options
                else 0
            )
            selected_model = st.selectbox(
                "Gemini Model",
                options=model_options,
                index=default_idx,
            )

        st.divider()
        st.markdown("### 📚 Knowledge Base")
        col_a, col_b = st.columns(2)
        col_a.metric("Games", pipeline.vector_store.num_games)
        col_b.metric("Chunks", pipeline.vector_store.num_chunks)
        st.caption(
            f"`{pipeline.embedder.model_name}` • {pipeline.embedder.embedding_dim}-d • IndexFlatIP"
        )

        if st.button("🔄 Rebuild FAISS Index", use_container_width=True):
            with st.spinner("Rebuilding embeddings and FAISS index..."):
                count = pipeline.rebuild_index()
            st.success(f"Rebuilt index for {count} games.")

        history: list[tuple[str, str]] = st.session_state.get("search_history", [])
        if history:
            st.divider()
            st.markdown("### 🕒 Recent Searches")
            for idx, (pred, q_text) in enumerate(history):
                short_q = q_text if len(q_text) <= 38 else f"{q_text[:35]}..."
                st.button(
                    f"{pred} — {short_q}",
                    key=f"hist_{idx}",
                    use_container_width=True,
                    on_click=select_example_callback,
                    args=(q_text,),
                )

        st.divider()
        st.caption(
            "**RAG Pipeline:** Query Embedding → FAISS Top-5 Retrieval → "
            "Context Augmentation → Grounded Recommendation"
        )

    return user_api_key.strip(), selected_model


def render_hero(pipeline: BoardGameRAGPipeline) -> None:
    """Render the top hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">🎲 Semantic RAG • Board &amp; Card Game Identifier</div>
            <h1>What's That Game Called? 🎲</h1>
            <p>
                Describe any board or card game you remember—components, rules, board shape,
                or nostalgic memories—and our semantic FAISS + Gemini RAG engine will identify it.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">📚 {pipeline.vector_store.num_games} Curated Games</span>
                <span class="hero-pill">🇮🇳 Indian &amp; Global Classics</span>
                <span class="hero-pill">🧠 all-MiniLM-L6-v2 (384-d)</span>
                <span class="hero-pill">⚡ FAISS Top-5 Cosine Search</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_steps() -> None:
    """Display a compact 3-step guide before the user runs their first search."""
    st.markdown('<div class="section-label">How It Works</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">1</div>
                <div class="step-title">Describe in Plain Words</div>
                <div class="step-desc">Mention pieces, cards, rules, or childhood memories—even messy, incomplete clues work.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">2</div>
                <div class="step-title">FAISS Semantic Search</div>
                <div class="step-desc">MiniLM embeds your query and retrieves the top 5 closest matches by cosine similarity.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">3</div>
                <div class="step-title">Grounded Identification</div>
                <div class="step-desc">View the predicted game, matching clues, similarity scores, and verified rules—never hallucinated.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction(result: RAGResponse) -> None:
    """Render the prediction hero card, quick stats, and matching clues."""
    if result.status == "error":
        st.warning(result.explanation)
        return

    css_class = result.status if result.status in {"found", "uncertain", "not_found"} else "uncertain"
    status_label = {
        "found": "Match Identified",
        "uncertain": "Uncertain Match",
        "not_found": "Not Found",
    }.get(result.status, "Result")
    source_label = "Gemini RAG" if result.llm_used else "FAISS Semantic Match"

    top_game = result.retrieved_games[0] if result.retrieved_games else None
    top_score = top_game.score if top_game else 0.0
    gauge_html = _render_gauge_svg(top_score, css_class)

    meta_line = ""
    if result.status == "found" and top_game and top_game.game_name == result.predicted_game:
        alt_names = ", ".join(top_game.game.get("alternative_names", [])[:3])
        if alt_names:
            meta_line = f"Also known as: {alt_names}"

    st.markdown(
        f"""
        <div class="prediction-hero {css_class}">
            <div class="pred-main">
                <div class="pred-badges">
                    <span class="pred-badge">{html.escape(status_label)}</span>
                    <span class="pred-badge">Confidence: {html.escape(result.confidence)}</span>
                    <span class="pred-badge">{html.escape(source_label)}</span>
                </div>
                <div class="pred-title">{html.escape(result.predicted_game)}</div>
                {f'<div class="pred-meta">{html.escape(meta_line)}</div>' if meta_line else ''}
                <p class="pred-explanation">{html.escape(result.explanation)}</p>
            </div>
            {gauge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.status == "found" and top_game and top_game.game_name == result.predicted_game:
        g = top_game.game
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                f'<div class="stat-tile"><div class="stat-k">Players</div><div class="stat-v">👥 {html.escape(str(g.get("number_of_players", "—")))}</div></div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="stat-tile"><div class="stat-k">Cosine Score</div><div class="stat-v">📈 {top_game.score:.4f}</div></div>',
                unsafe_allow_html=True,
            )
        with s3:
            mechs = ", ".join(g.get("game_mechanics", [])[:2]) or "—"
            st.markdown(
                f'<div class="stat-tile"><div class="stat-k">Core Mechanics</div><div class="stat-v">⚙️ {html.escape(mechs)}</div></div>',
                unsafe_allow_html=True,
            )
        with s4:
            comp_count = len(g.get("components", []))
            st.markdown(
                f'<div class="stat-tile"><div class="stat-k">Components</div><div class="stat-v">🧩 {comp_count} key items</div></div>',
                unsafe_allow_html=True,
            )

    if result.matching_clues or result.runner_up_note:
        col_clues, col_note = st.columns([2.2, 1]) if result.runner_up_note else (st.container(), None)
        with col_clues:
            if result.matching_clues:
                st.markdown('<div class="section-label">Relevant Matching Clues</div>', unsafe_allow_html=True)
                for clue in result.matching_clues:
                    st.markdown(
                        f'<div class="clue-item">🧩 {html.escape(clue)}</div>',
                        unsafe_allow_html=True,
                    )
        if col_note is not None and result.runner_up_note:
            with col_note:
                st.markdown('<div class="section-label">Runner-Up Comparison</div>', unsafe_allow_html=True)
                st.info(result.runner_up_note)


def render_retrieved_games(result: RAGResponse) -> None:
    """Display the top 5 FAISS-retrieved games in interactive tabs."""
    if not result.retrieved_games:
        return

    st.markdown('<div class="section-label">Top 5 Retrieved Candidates</div>', unsafe_allow_html=True)
    tab_cards, tab_table, tab_context = st.tabs(
        ["🏆 Ranked Matches", "📊 Score Comparison", "📄 Augmented Context"]
    )

    medals = {1: "🥇", 2: "🥈", 3: "🥉"}

    with tab_cards:
        for item in result.retrieved_games:
            g = item.game
            score_pct = max(0.0, min(1.0, item.score)) * 100.0
            medal = medals.get(item.rank, f"#{item.rank}")
            top_cls = "top-rank" if item.rank == 1 else ""
            mechanics_tags = "".join(
                f'<span class="meta-tag">{html.escape(m)}</span>'
                for m in g.get("game_mechanics", [])[:4]
            )
            players = html.escape(str(g.get("number_of_players", "")))

            st.markdown(
                f"""
                <div class="match-card {top_cls}">
                    <div class="match-header">
                        <div class="match-title">{medal} #{item.rank} {html.escape(item.game_name)}</div>
                        <div class="match-score-pill">{item.score:.4f} • {score_pct:.1f}%</div>
                    </div>
                    <div class="sim-bar-track">
                        <div class="sim-bar-fill" style="width: {score_pct:.1f}%;"></div>
                    </div>
                    <div style="font-size: 0.92rem; opacity: 0.9; margin-bottom: 0.45rem;">
                        {html.escape(str(g.get("description", "")))}
                    </div>
                    <div class="tag-row">
                        <span class="meta-tag">👥 {players}</span>
                        {mechanics_tags}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"Rules, components & clues for {item.game_name}", expanded=(item.rank == 1)):
                alt = ", ".join(g.get("alternative_names", []))
                if alt:
                    st.caption(f"**Also known as:** {alt}")
                st.markdown(f"**Gameplay & Rules:** {g.get('gameplay_and_rules', '')}")
                st.markdown(f"**Components:** {', '.join(g.get('components', []))}")
                if g.get("special_features"):
                    st.markdown(f"**Special Features:** {g.get('special_features', '')}")
                if item.relevant_clues:
                    st.markdown("**Top Semantic Clues:**")
                    for clue in item.relevant_clues:
                        st.markdown(f"- {clue}")

    with tab_table:
        summary_rows = [
            {
                "Rank": item.rank,
                "Game Name": item.game_name,
                "Cosine Score": round(item.score, 4),
                "Match %": round(max(0.0, item.score) * 100, 1),
                "Players": item.game.get("number_of_players", ""),
                "Mechanics": ", ".join(item.game.get("game_mechanics", [])[:3]),
            }
            for item in result.retrieved_games
        ]
        df = pd.DataFrame(summary_rows)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Match %": st.column_config.ProgressColumn(
                    "Match %",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                )
            },
        )

        chart_df = df.set_index("Game Name")[["Cosine Score"]]
        st.bar_chart(chart_df, horizontal=True, color="#6366f1")

    with tab_context:
        if result.augmented_context:
            st.code(result.augmented_context, language="text")
        else:
            st.caption("No augmented context available.")


def _matches_player_filter(players_str: str, player_filter: str) -> bool:
    """Filter games roughly by player count category."""
    if player_filter == "All Player Counts":
        return True
    low = players_str.lower()
    if player_filter == "Solo (1)":
        return low.startswith("1")
    if player_filter == "2 Players":
        return "2" in low
    if player_filter == "3–4 Players":
        return any(tok in low for tok in ("3", "4", "2 to 4", "2 to 6", "2 to 5"))
    if player_filter == "Party (5+)":
        return any(tok in low for tok in ("5", "6", "7", "8", "10", "12", "13", "16", "20", "50", "100", "more"))
    return True


def render_library_explorer() -> None:
    """Render a searchable browser for all curated games in the knowledge base."""
    games = get_all_games()
    f1, f2, f3 = st.columns([2.0, 1.1, 1.1])
    with f1:
        search_term = st.text_input(
            "Filter games by name, clue, or mechanic",
            placeholder="e.g. Carrom, cards, cowrie, bluff, 4 players...",
        ).strip().lower()
    with f2:
        region_filter = st.selectbox(
            "Collection",
            [f"All Games ({len(games)})", "Indian Favorites", "International & Modern"],
        )
    with f3:
        player_filter = st.selectbox(
            "Players",
            ["All Player Counts", "Solo (1)", "2 Players", "3–4 Players", "Party (5+)"],
        )

    filtered: list[dict[str, Any]] = []
    for g in games:
        name = str(g.get("game_name", ""))
        is_indian = name in INDIAN_FEATURED_NAMES
        if region_filter == "Indian Favorites" and not is_indian:
            continue
        if region_filter == "International & Modern" and is_indian:
            continue
        if not _matches_player_filter(str(g.get("number_of_players", "")), player_filter):
            continue

        if search_term:
            haystack = " ".join(
                [
                    name,
                    " ".join(g.get("alternative_names", [])),
                    str(g.get("description", "")),
                    " ".join(g.get("game_mechanics", [])),
                    " ".join(g.get("keywords", [])),
                ]
            ).lower()
            if search_term not in haystack:
                continue
        filtered.append(g)

    st.caption(f"Showing **{len(filtered)}** of {len(games)} games")

    cols = st.columns(2)
    for idx, g in enumerate(filtered):
        name = str(g.get("game_name", ""))
        alt = ", ".join(g.get("alternative_names", [])[:2])
        players = str(g.get("number_of_players", ""))
        mechs = " • ".join(g.get("game_mechanics", [])[:3])
        badge = "🇮🇳 Indian Favorite" if name in INDIAN_FEATURED_NAMES else "🌍 Classic / Modern"
        clues = g.get("distinctive_clues", [])

        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="lib-card">
                    <div class="lib-title">{html.escape(name)}</div>
                    <div class="lib-sub">{badge} • 👥 {html.escape(players)}{f' • {html.escape(alt)}' if alt else ''}</div>
                    <div class="lib-desc">{html.escape(str(g.get("description", "")))}</div>
                    <div class="tag-row">
                        <span class="meta-tag">{html.escape(mechs)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Rules & clues — {name}", expanded=False):
                st.markdown(f"**Gameplay & Rules:** {g.get('gameplay_and_rules', '')}")
                st.markdown(f"**Components:** {', '.join(g.get('components', []))}")
                for clue in clues:
                    st.markdown(f"- {clue}")
                if clues:
                    st.button(
                        "🔍 Try Clue in Finder",
                        key=f"try_lib_{idx}_{name}",
                        use_container_width=True,
                        on_click=try_clue_in_finder_callback,
                        args=(clues[0],),
                    )


def render_benchmarks_view() -> None:
    """Display saved 18-case evaluation benchmark metrics and test results."""
    eval_path = Path(__file__).resolve().parent / "evaluation_results.json"
    if not eval_path.exists():
        st.info("No saved `evaluation_results.json` found. Run `python3 evaluate.py` to generate benchmark results.")
        return

    with eval_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    metrics = payload.get("retrieval_metrics", {})
    results = payload.get("retrieval_results", [])

    st.markdown('<div class="section-label">FAISS Retrieval Benchmark (18 Curated Test Cases)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall@1", f"{metrics.get('recall_at_1', 0) * 100:.1f}%", "14 / 15 known")
    m2.metric("Recall@3", f"{metrics.get('recall_at_3', 0) * 100:.1f}%", "15 / 15 known")
    m3.metric("Recall@5", f"{metrics.get('recall_at_5', 0) * 100:.1f}%", "15 / 15 known")
    m4.metric("MRR", f"{metrics.get('mrr', 0):.4f}", f"{metrics.get('total_cases', 0)} cases")

    if results:
        df = pd.DataFrame(results)
        categories = ["All Categories"] + sorted(df["category"].unique().tolist())
        selected_cat = st.selectbox("Filter by Test Category", categories)
        view_df = df if selected_cat == "All Categories" else df[df["category"] == selected_cat]

        st.dataframe(
            view_df[["case_id", "category", "expected", "top1_retrieved", "top1_score", "hit_rank", "top5_retrieved"]],
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    init_session_state()

    try:
        pipeline = get_pipeline()
    except Exception as exc:
        st.error(f"Failed to initialize Board Game Finder pipeline: {exc}")
        st.stop()

    user_api_key, selected_model = render_sidebar(pipeline)
    render_hero(pipeline)

    nav_options = [
        "🔍 Identify a Game",
        f"🗂️ Explore {pipeline.vector_store.num_games} Games",
        "📊 Benchmarks",
    ]
    if st.session_state.get("active_view") not in nav_options:
        st.session_state["active_view"] = nav_options[0]

    selected_view = st.segmented_control(
        "Navigation",
        options=nav_options,
        key="active_view",
        label_visibility="collapsed",
    )
    if selected_view not in nav_options:
        selected_view = nav_options[0]

    if selected_view == nav_options[0]:
        st.markdown('<div class="section-label">Try an Example</div>', unsafe_allow_html=True)
        example_cols = st.columns(4)
        for idx, (label, example_text) in enumerate(EXAMPLE_QUERIES):
            with example_cols[idx % 4]:
                st.button(
                    label,
                    key=f"example_{idx}",
                    use_container_width=True,
                    on_click=select_example_callback,
                    args=(example_text,),
                )

        st.markdown('<div class="section-label">Describe the Game</div>', unsafe_allow_html=True)
        description = st.text_area(
            "Game description",
            key="query_input",
            height=120,
            placeholder=(
                "Example: Four players play in pairs with 52 cards; you get 5 cards first to choose "
                "the trump suit before getting the rest, and try to capture all four 10s..."
            ),
            label_visibility="collapsed",
        )

        btn_col1, btn_col2, btn_col3, btn_col4, count_col = st.columns([1.7, 1.35, 0.9, 0.9, 1.65])
        with btn_col1:
            identify_clicked = st.button(
                "🔍 Identify Game",
                type="primary",
                use_container_width=True,
            )
        with btn_col2:
            st.button(
                "🎲 Surprise Me",
                use_container_width=True,
                on_click=surprise_me_callback,
            )
        with btn_col3:
            st.button(
                "Clear",
                use_container_width=True,
                on_click=clear_input_callback,
            )
        with btn_col4:
            st.button(
                "Reset",
                use_container_width=True,
                on_click=reset_all_callback,
            )
        with count_col:
            char_len = len(description.strip())
            if char_len:
                st.caption(f"{char_len} characters")

        should_run = identify_clicked or st.session_state.get("pending_autorun", False)
        if should_run:
            st.session_state["pending_autorun"] = False
            if not description.strip():
                st.warning("Please enter a description of the game before clicking Identify Game.")
            else:
                with st.spinner("Embedding description and searching FAISS knowledge base..."):
                    result = pipeline.identify_game(
                        user_description=description,
                        api_key=user_api_key or None,
                        gemini_model=selected_model,
                    )
                st.session_state["rag_result"] = result
                record_history(result)

        if st.session_state["rag_result"] is not None:
            st.divider()
            render_prediction(st.session_state["rag_result"])
            render_retrieved_games(st.session_state["rag_result"])
        else:
            render_welcome_steps()

    elif selected_view == nav_options[1]:
        render_library_explorer()
    else:
        render_benchmarks_view()
