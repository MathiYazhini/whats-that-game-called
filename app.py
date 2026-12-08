"""Streamlit web application for 'What's That Game Called? 🎲'.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rag_pipeline import (
    DEFAULT_GEMINI_MODEL,
    BoardGameRAGPipeline,
    RAGResponse,
    resolve_gemini_api_key,
)

EXAMPLE_QUERIES: list[tuple[str, str]] = [
    (
        "Carrom (Indian classic)",
        "You dust a square wooden board with white powder and flick a heavy disc with your finger to sink black, white, and one red coin into corner pockets.",
    ),
    (
        "Teen Patti (Conversational)",
        "That Indian card game everyone plays during Diwali where each person only gets 3 cards and you can bet blind without looking.",
    ),
    (
        "Business (Indian property)",
        "A childhood board game with Indian paper money where you buy Mumbai, Delhi, Petrol Pump, and build plastic houses and hotels.",
    ),
    (
        "29 Card Game (Rules clue)",
        "A 4-player partnership game using only 32 cards from 7 to Ace where the Jack is worth 3 points, 9 is worth 2 points, and trump is kept face down.",
    ),
    (
        "Codenames (Party clue)",
        "A 5x5 grid of random words on the table where one person gives a single word plus a number clue, and touching the black card loses immediately.",
    ),
    (
        "Vague / Ambiguous",
        "A two-player board game played on a checkered 8x8 board with black and white pieces.",
    ),
    (
        "Unknown Game (Test)",
        "A battle royale video game where 100 players parachute onto an island and collect guns as the storm circle shrinks.",
    ),
]

st.set_page_config(
    page_title="What's That Game Called? 🎲",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-box {
    padding: 1.35rem 1.6rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    color: #f8fafc;
    margin-bottom: 1.25rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hero-box h1 {
    margin: 0 0 0.35rem 0;
    font-size: 2rem;
    color: #ffffff;
}
.hero-box p {
    margin: 0;
    color: #cbd5e1;
    font-size: 1rem;
}
.result-card {
    padding: 1.25rem 1.4rem;
    border-radius: 12px;
    border-left: 6px solid #10b981;
    background-color: rgba(16, 185, 129, 0.08);
    margin-bottom: 1rem;
}
.result-card.uncertain {
    border-left-color: #f59e0b;
    background-color: rgba(245, 158, 11, 0.08);
}
.result-card.not_found {
    border-left-color: #ef4444;
    background-color: rgba(239, 68, 68, 0.08);
}
.result-title {
    font-size: 1.55rem;
    font-weight: 700;
    margin: 0.2rem 0 0.5rem 0;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    background: rgba(148, 163, 184, 0.2);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading sentence-transformer model & FAISS index...")
def get_pipeline() -> BoardGameRAGPipeline:
    """Initialize and cache the RAG pipeline across Streamlit reruns."""
    return BoardGameRAGPipeline()


def init_session_state() -> None:
    """Ensure required Streamlit session state keys exist."""
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""
    if "rag_result" not in st.session_state:
        st.session_state["rag_result"] = None


def clear_input_callback() -> None:
    st.session_state["query_input"] = ""


def reset_all_callback() -> None:
    st.session_state["query_input"] = ""
    st.session_state["rag_result"] = None


def set_example_callback(text: str) -> None:
    st.session_state["query_input"] = text


def render_sidebar(pipeline: BoardGameRAGPipeline) -> tuple[str, str]:
    """Render sidebar settings, API configuration, and FAISS index management."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        env_key = resolve_gemini_api_key()
        if env_key:
            st.success("Gemini API key detected from environment/secrets.")
            user_api_key = st.text_input(
                "Override Gemini API Key (optional)",
                type="password",
                help="Leave blank to use the configured environment variable or secret.",
            )
        else:
            st.warning("No Gemini API key detected in environment.")
            user_api_key = st.text_input(
                "Enter Gemini API Key",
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
        st.subheader("📚 Knowledge Base & FAISS")
        col_a, col_b = st.columns(2)
        col_a.metric("Games", pipeline.vector_store.num_games)
        col_b.metric("Chunks", pipeline.vector_store.num_chunks)
        st.caption(
            f"Embedding model: `{pipeline.embedder.model_name}` "
            f"({pipeline.embedder.embedding_dim}-dim, cosine via IndexFlatIP)"
        )

        if st.button("🔄 Rebuild FAISS Index", use_container_width=True):
            with st.spinner("Rebuilding embeddings and FAISS index..."):
                count = pipeline.rebuild_index()
            st.success(f"Rebuilt FAISS index for {count} games.")

        st.divider()
        st.markdown(
            "**RAG Workflow**\n"
            "1. Query Embedding (`all-MiniLM-L6-v2`)\n"
            "2. FAISS Cosine Similarity (Top 5)\n"
            "3. Context Augmentation\n"
            "4. Grounded Gemini Reasoning"
        )

    return user_api_key.strip(), selected_model


def render_prediction(result: RAGResponse) -> None:
    """Render the prediction card and grounded matching clues."""
    if result.status == "error":
        st.warning(result.explanation)
        return

    css_class = result.status if result.status in {"found", "uncertain", "not_found"} else "uncertain"
    status_label = {
        "found": "Match Identified",
        "uncertain": "Uncertain Match",
        "not_found": "Not Found",
    }.get(result.status, "Result")
    source_label = "Gemini RAG" if result.llm_used else "FAISS Semantic Retrieval"

    st.markdown(
        f"""
        <div class="result-card {css_class}">
            <span class="badge">{status_label} • Confidence: {result.confidence} • {source_label}</span>
            <div class="result-title">{result.predicted_game}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 💡 Grounded Explanation")
    st.write(result.explanation)

    if result.matching_clues:
        st.markdown("### 🧩 Relevant Matching Clues")
        for clue in result.matching_clues:
            st.markdown(f"- {clue}")

    if result.runner_up_note:
        st.info(f"**Comparison Note:** {result.runner_up_note}")


def render_retrieved_games(result: RAGResponse) -> None:
    """Display the top 5 FAISS-retrieved games with similarity scores and metadata."""
    if not result.retrieved_games:
        return

    st.markdown("### 🔍 Top 5 Retrieved Games (FAISS Cosine Similarity)")

    summary_rows = [
        {
            "Rank": item.rank,
            "Game Name": item.game_name,
            "Similarity Score": round(item.score, 4),
            "Match %": f"{max(0.0, item.score) * 100:.1f}%",
            "Players": item.game.get("number_of_players", ""),
            "Mechanics": ", ".join(item.game.get("game_mechanics", [])[:3]),
        }
        for item in result.retrieved_games
    ]
    st.dataframe(
        pd.DataFrame(summary_rows),
        use_container_width=True,
        hide_index=True,
    )

    for item in result.retrieved_games:
        g = item.game
        score_pct = max(0.0, min(1.0, item.score))
        header = (
            f"#{item.rank} — {item.game_name} "
            f"(Similarity: {item.score:.4f} / {score_pct * 100:.1f}%)"
        )
        with st.expander(header, expanded=(item.rank == 1)):
            st.progress(score_pct)
            alt = ", ".join(g.get("alternative_names", []))
            if alt:
                st.caption(f"**Also known as:** {alt} | **Players:** {g.get('number_of_players', '')}")
            else:
                st.caption(f"**Players:** {g.get('number_of_players', '')}")

            st.write(g.get("description", ""))
            st.markdown(f"**Gameplay & Rules:** {g.get('gameplay_and_rules', '')}")
            st.markdown(f"**Components:** {', '.join(g.get('components', []))}")
            st.markdown(f"**Mechanics:** {', '.join(g.get('game_mechanics', []))}")
            if item.relevant_clues:
                st.markdown("**Top Semantic Clues:**")
                for clue in item.relevant_clues:
                    st.markdown(f"- {clue}")

    if result.augmented_context:
        with st.expander("📄 Inspect Augmented Context Sent to Gemini"):
            st.code(result.augmented_context, language="text")


def main() -> None:
    init_session_state()

    try:
        pipeline = get_pipeline()
    except Exception as exc:
        st.error(f"Failed to initialize Board Game Finder pipeline: {exc}")
        st.stop()

    user_api_key, selected_model = render_sidebar(pipeline)

    st.markdown(
        """
        <div class="hero-box">
            <h1>What's That Game Called? 🎲</h1>
            <p>
                Describe any board or card game you remember—rules, pieces, cards, or childhood memories—and
                our semantic FAISS + Gemini RAG engine will identify it using only verified knowledge base facts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### ✨ Try an Example Description")
    example_cols = st.columns(4)
    for idx, (label, example_text) in enumerate(EXAMPLE_QUERIES):
        with example_cols[idx % 4]:
            st.button(
                label,
                key=f"example_{idx}",
                use_container_width=True,
                on_click=set_example_callback,
                args=(example_text,),
            )

    st.markdown("#### 📝 Describe the Game")
    description = st.text_area(
        "Game description",
        key="query_input",
        height=130,
        placeholder=(
            "Example: Four players play in pairs with 52 cards; you get 5 cards first to choose "
            "the trump suit before getting the rest, and try to capture all four 10s..."
        ),
        label_visibility="collapsed",
    )

    btn_col1, btn_col2, btn_col3, _ = st.columns([1.6, 1.1, 1.1, 3.2])
    with btn_col1:
        identify_clicked = st.button(
            "🔍 Identify Game",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        st.button(
            "🧹 Clear Input",
            use_container_width=True,
            on_click=clear_input_callback,
        )
    with btn_col3:
        st.button(
            "♻️ Reset All",
            use_container_width=True,
            on_click=reset_all_callback,
        )

    if identify_clicked:
        if not description.strip():
            st.warning("Please enter a description of the game before clicking Identify Game.")
        else:
            with st.spinner("Embedding description, searching FAISS index, and consulting Gemini..."):
                result = pipeline.identify_game(
                    user_description=description,
                    api_key=user_api_key or None,
                    gemini_model=selected_model,
                )
            st.session_state["rag_result"] = result

    if st.session_state["rag_result"] is not None:
        st.divider()
        render_prediction(st.session_state["rag_result"])
        render_retrieved_games(st.session_state["rag_result"])


if __name__ == "__main__":
    main()
