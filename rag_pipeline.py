"""RAG pipeline combining FAISS semantic retrieval with Gemini grounded generation.

Workflow:
    User Description -> Query Embedding -> FAISS Top-5 Retrieval
    -> Context Augmentation -> Gemini LLM -> Grounded Recommendation
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv

from embeddings import DEFAULT_KB_PATH, GameEmbedder
from vector_store import DEFAULT_INDEX_DIR, GameVectorStore, RetrievedGame

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
NOT_FOUND_MESSAGE = "Game not found in the knowledge base"

SYSTEM_INSTRUCTION = """You are an expert board and card game identifier inside a Retrieval-Augmented Generation (RAG) system.

STRICT GROUNDING RULES:
1. Analyze the user's natural-language game description carefully.
2. Compare the description ONLY against the Top 5 retrieved games provided in the context.
3. Identify the most likely matching game ONLY if the retrieved context clearly supports it.
4. Explain WHY the game matches by citing specific mechanics, components, rules, or clues directly from the retrieved context.
5. NEVER invent, assume, or add rules, components, player counts, or features from outside memory that are NOT stated in the retrieved context.
6. If the description is too vague or fits multiple retrieved games without enough evidence to pick one confidently, set status to "uncertain", name the plausible retrieved candidate(s), and explain what distinguishing details are missing.
7. If NONE of the retrieved games genuinely match the user's description (for example, it describes a video game, outdoor sport, or a game absent from the retrieved context), set status to "not_found" and set predicted_game to exactly: "Game not found in the knowledge base".

Return ONLY a valid JSON object with this exact schema:
{
  "status": "found" | "uncertain" | "not_found",
  "predicted_game": "<exact game_name from context, or descriptive uncertain label, or 'Game not found in the knowledge base'>",
  "confidence": "high" | "medium" | "low" | "none",
  "explanation": "<clear, grounded explanation referencing only facts from the retrieved context>",
  "matching_clues": ["<specific clue or fact from retrieved context matching user input>"],
  "runner_up_note": "<brief comparison with close runner-up if relevant, else empty string>"
}
"""


@dataclass
class RAGResponse:
    """Structured output produced by the Board Game Finder RAG pipeline."""

    query: str
    status: str  # "found" | "uncertain" | "not_found" | "error"
    predicted_game: str
    confidence: str
    explanation: str
    matching_clues: list[str] = field(default_factory=list)
    runner_up_note: str = ""
    retrieved_games: list[RetrievedGame] = field(default_factory=list)
    augmented_context: str = ""
    llm_model: str = ""
    llm_used: bool = False
    error_message: str = ""


def _clean_api_key(raw: str | None) -> str | None:
    """Trim whitespace and accidental surrounding quotes from an API key."""
    if not raw:
        return None
    cleaned = str(raw).strip().strip('"').strip("'").strip()
    return cleaned or None


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve Gemini API key from explicit arg, env vars, Colab Secrets, or Streamlit secrets."""
    cleaned_explicit = _clean_api_key(explicit_key)
    if cleaned_explicit:
        return cleaned_explicit

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        cleaned_env = _clean_api_key(os.getenv(env_name))
        if cleaned_env:
            return cleaned_env

    # Google Colab Secrets support
    try:
        from google.colab import userdata  # type: ignore

        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            cleaned_colab = _clean_api_key(userdata.get(secret_name))
            if cleaned_colab:
                return cleaned_colab
    except Exception:
        pass

    # Streamlit secrets.toml support
    try:
        import streamlit as st

        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if secret_name in st.secrets:
                cleaned_st = _clean_api_key(st.secrets[secret_name])
                if cleaned_st:
                    return cleaned_st
    except Exception:
        pass

    return None


def build_context_augmentation(retrieved_games: list[RetrievedGame]) -> str:
    """Format the top retrieved games into a structured context prompt block."""
    if not retrieved_games:
        return "No candidate games were retrieved from the knowledge base."

    blocks: list[str] = []
    for item in retrieved_games:
        g = item.game
        alt = ", ".join(g.get("alternative_names", [])) or "None"
        components = ", ".join(g.get("components", []))
        mechanics = ", ".join(g.get("game_mechanics", []))
        clues = " | ".join(g.get("distinctive_clues", []))

        block = (
            f"[Candidate #{item.rank} | Cosine Similarity: {item.score:.4f}]\n"
            f"Game Name: {g.get('game_name', '')}\n"
            f"Alternative Names: {alt}\n"
            f"Players: {g.get('number_of_players', '')}\n"
            f"Description: {g.get('description', '')}\n"
            f"Gameplay & Rules: {g.get('gameplay_and_rules', '')}\n"
            f"Components: {components}\n"
            f"Mechanics: {mechanics}\n"
            f"Special Features: {g.get('special_features', '')}\n"
            f"Distinctive Clues: {clues}"
        )
        blocks.append(block)

    return "\n\n---\n\n".join(blocks)


def _parse_gemini_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse JSON payload returned by Gemini."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _build_retrieval_fallback(
    query: str,
    retrieved: list[RetrievedGame],
    context_str: str,
    target_model: str,
    error_reason: str,
) -> RAGResponse:
    """Build an honest, grounded fallback result from FAISS retrieval when LLM is unavailable."""
    if not retrieved:
        return RAGResponse(
            query=query,
            status="not_found",
            predicted_game=NOT_FOUND_MESSAGE,
            confidence="none",
            explanation="No matching games were found in the knowledge base.",
            retrieved_games=[],
            augmented_context=context_str,
            llm_model=target_model,
            llm_used=False,
            error_message=error_reason,
        )

    top1 = retrieved[0]
    top2 = retrieved[1] if len(retrieved) > 1 else None

    if top1.score < 0.42:
        status = "not_found"
        predicted_game = NOT_FOUND_MESSAGE
        confidence = "low"
        explanation = (
            f"No game in the knowledge base closely matched your description "
            f"(highest semantic similarity was {top1.score:.4f} for {top1.game_name})."
        )
    elif top1.score < 0.48 or (top2 is not None and (top1.score - top2.score) < 0.03 and top1.score < 0.65):
        status = "uncertain"
        if top2 is not None and (top1.score - top2.score) < 0.05:
            predicted_game = f"Uncertain ({top1.game_name} or {top2.game_name})"
            explanation = (
                f"Several clues match both {top1.game_name} ({top1.score:.4f}) and "
                f"{top2.game_name} ({top2.score:.4f}). Try adding a distinguishing rule or component."
            )
        else:
            predicted_game = f"Uncertain (Closest: {top1.game_name})"
            explanation = (
                f"Closest semantic match is {top1.game_name} ({top1.score:.4f}), "
                f"though evidence is moderate. {top1.game.get('description', '')}"
            )
        confidence = "medium" if top1.score >= 0.48 else "low"
    else:
        status = "found"
        predicted_game = top1.game_name
        confidence = "high" if top1.score >= 0.65 else "medium"
        explanation = (
            f"Matched via FAISS semantic similarity ({top1.score:.4f}): "
            f"{top1.game.get('description', '')}"
        )

    return RAGResponse(
        query=query,
        status=status,
        predicted_game=predicted_game,
        confidence=confidence,
        explanation=explanation,
        matching_clues=top1.relevant_clues,
        runner_up_note=(
            f"Closest runner-up: {top2.game_name} ({top2.score:.4f})."
            if top2 is not None and status == "found"
            else ""
        ),
        retrieved_games=retrieved,
        augmented_context=context_str,
        llm_model=target_model,
        llm_used=False,
        error_message=error_reason,
    )


class BoardGameRAGPipeline:
    """End-to-end semantic retrieval and Gemini RAG pipeline."""

    def __init__(
        self,
        kb_path: Path | str = DEFAULT_KB_PATH,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        model_name: str = DEFAULT_GEMINI_MODEL,
        top_k: int = 5,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.top_k = top_k

        self.embedder = GameEmbedder()
        self.vector_store = GameVectorStore(index_dir=self.index_dir)
        self.vector_store.load_or_build(embedder=self.embedder, kb_path=self.kb_path)

    def rebuild_index(self) -> int:
        """Rebuild and save the FAISS vector index from the JSON knowledge base."""
        return self.vector_store.rebuild(embedder=self.embedder, kb_path=self.kb_path)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedGame]:
        """Run semantic embedding + FAISS cosine search for the user description."""
        k = top_k or self.top_k
        return self.vector_store.search(query=query, embedder=self.embedder, top_k=k)

    def identify_game(
        self,
        user_description: str,
        api_key: str | None = None,
        top_k: int | None = None,
        gemini_model: str | None = None,
    ) -> RAGResponse:
        """Execute full RAG workflow for a user's natural-language game description."""
        cleaned_query = (user_description or "").strip()
        if not cleaned_query:
            return RAGResponse(
                query="",
                status="error",
                predicted_game="",
                confidence="none",
                explanation="Please enter a description of the game you are looking for.",
                error_message="Empty query description.",
            )

        retrieved = self.retrieve(cleaned_query, top_k=top_k)
        context_str = build_context_augmentation(retrieved)

        resolved_key = resolve_gemini_api_key(api_key)
        target_model = (gemini_model or self.model_name).strip()

        if not resolved_key:
            return _build_retrieval_fallback(
                query=cleaned_query,
                retrieved=retrieved,
                context_str=context_str,
                target_model=target_model,
                error_reason="Missing GEMINI_API_KEY / GOOGLE_API_KEY.",
            )

        user_prompt = (
            f"USER DESCRIPTION:\n\"\"\"\n{cleaned_query}\n\"\"\"\n\n"
            f"RETRIEVED KNOWLEDGE BASE CANDIDATES (Top {len(retrieved)}):\n"
            f"{context_str}\n\n"
            "Analyze the user description against ONLY these retrieved candidates and return the JSON response."
        )

        try:
            genai.configure(api_key=resolved_key)
            model = genai.GenerativeModel(
                model_name=target_model,
                system_instruction=SYSTEM_INSTRUCTION,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            response = model.generate_content(user_prompt)
            raw_text = response.text or ""
            parsed = _parse_gemini_json(raw_text)

            status = str(parsed.get("status", "uncertain")).lower().strip()
            if status not in {"found", "uncertain", "not_found"}:
                status = "uncertain"

            predicted_game = str(parsed.get("predicted_game", "")).strip()
            if status == "not_found" or not predicted_game:
                if status == "not_found":
                    predicted_game = NOT_FOUND_MESSAGE
                else:
                    predicted_game = "Uncertain match"

            confidence = str(parsed.get("confidence", "medium")).lower().strip()
            explanation = str(parsed.get("explanation", "")).strip()
            clues = [str(c) for c in parsed.get("matching_clues", []) if str(c).strip()]
            runner_up = str(parsed.get("runner_up_note", "")).strip()

            return RAGResponse(
                query=cleaned_query,
                status=status,
                predicted_game=predicted_game,
                confidence=confidence,
                explanation=explanation,
                matching_clues=clues,
                runner_up_note=runner_up,
                retrieved_games=retrieved,
                augmented_context=context_str,
                llm_model=target_model,
                llm_used=True,
            )

        except Exception as exc:
            return _build_retrieval_fallback(
                query=cleaned_query,
                retrieved=retrieved,
                context_str=context_str,
                target_model=target_model,
                error_reason=str(exc),
            )
