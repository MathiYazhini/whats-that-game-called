"""Data processing and Sentence Transformer embedding generation for Board Game Finder.

Loads the JSON knowledge base, builds rich text documents while preserving full
game metadata, and generates L2-normalized embeddings with `all-MiniLM-L6-v2`
for cosine-similarity matching.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_KB_PATH = Path(__file__).resolve().parent / "board_games.json"


@dataclass(frozen=True)
class GameDocument:
    """Pairs a preprocessed embedding document chunk with its original game metadata."""

    doc_id: int
    game_id: int
    chunk_type: str
    text: str
    metadata: dict[str, Any]


def preprocess_text(text: str) -> str:
    """Normalize whitespace and clean control characters for embedding consistency."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    return cleaned


def load_knowledge_base(kb_path: Path | str = DEFAULT_KB_PATH) -> list[dict[str, Any]]:
    """Load the board game JSON knowledge base from disk."""
    path = Path(kb_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge base file not found at {path}. "
            "Run `python3 create_knowledge_base.py` to generate it."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Knowledge base at {path} must be a non-empty JSON list.")
    return data


def format_game_chunks(game: dict[str, Any]) -> list[tuple[str, str]]:
    """Convert a structured game record into compact chunks within MiniLM's 256-token limit.

    Splitting into two focused views (overview/clues vs. rules/components) prevents
    tail truncation while preserving full semantic coverage across all metadata fields.
    """
    name = game.get("game_name", "")
    alt_names = ", ".join(game.get("alternative_names", []))
    clues = "; ".join(game.get("distinctive_clues", []))
    components = ", ".join(game.get("components", []))
    mechanics = ", ".join(game.get("game_mechanics", []))
    keywords = ", ".join(game.get("keywords", []))

    overview_parts = [
        f"Game: {name}.",
        f"Also known as: {alt_names}." if alt_names else "",
        f"Description: {game.get('description', '')}",
        f"Distinctive clues: {clues}." if clues else "",
        f"Special features: {game.get('special_features', '')}",
        f"Keywords: {keywords}." if keywords else "",
    ]
    rules_parts = [
        f"Game: {name}.",
        f"Players: {game.get('number_of_players', '')}.",
        f"Gameplay and rules: {game.get('gameplay_and_rules', '')}",
        f"Components: {components}." if components else "",
        f"Game mechanics: {mechanics}." if mechanics else "",
    ]

    return [
        ("overview_clues", preprocess_text(" ".join(p for p in overview_parts if p))),
        ("rules_components", preprocess_text(" ".join(p for p in rules_parts if p))),
    ]


def prepare_documents(games: list[dict[str, Any]]) -> list[GameDocument]:
    """Build GameDocument chunks preserving exact links to original game metadata."""
    documents: list[GameDocument] = []
    doc_idx = 0
    for game_idx, game in enumerate(games):
        for chunk_type, chunk_text in format_game_chunks(game):
            documents.append(
                GameDocument(
                    doc_id=doc_idx,
                    game_id=game_idx,
                    chunk_type=chunk_type,
                    text=chunk_text,
                    metadata=game,
                )
            )
            doc_idx += 1
    return documents


class GameEmbedder:
    """Wrapper around SentenceTransformer(`all-MiniLM-L6-v2`) with L2 normalization."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self.model = self._load_model(model_name)
        self.embedding_dim: int = int(self.model.get_sentence_embedding_dimension())

    @staticmethod
    def _load_model(model_name: str) -> SentenceTransformer:
        """Load SentenceTransformer, falling back to local cache when offline."""
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode game documents into float32 L2-normalized vectors."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        cleaned = [preprocess_text(t) for t in texts]
        vectors = self.model.encode(
            cleaned,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a natural-language user query into a (1, dim) normalized float32 vector."""
        cleaned = preprocess_text(query)
        if not cleaned:
            raise ValueError("Query description must not be empty.")

        vector = self.model.encode(
            [cleaned],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vector, dtype=np.float32)

    def rank_clues(self, query: str, clues: list[str], top_n: int = 3) -> list[tuple[str, float]]:
        """Rank a retrieved game's distinctive clues by semantic similarity to the query."""
        if not clues or not query.strip():
            return []
        query_vec = self.encode_query(query)[0]
        clue_vecs = self.encode_documents(clues)
        sims = clue_vecs @ query_vec
        ranked = sorted(
            zip(clues, [float(s) for s in sims]),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_n]
