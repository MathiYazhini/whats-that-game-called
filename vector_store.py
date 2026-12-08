"""FAISS vector database for semantic board game retrieval.

Stores L2-normalized game embeddings in a FAISS `IndexFlatIP` index (which
computes exact cosine similarity), preserves the 1-to-1 link with full game
metadata, and supports saving, loading, and rebuilding the index.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from embeddings import (
    DEFAULT_KB_PATH,
    GameDocument,
    GameEmbedder,
    load_knowledge_base,
    prepare_documents,
)

DEFAULT_INDEX_DIR = Path(__file__).resolve().parent / "faiss_index"
INDEX_FILENAME = "games.index"
METADATA_FILENAME = "metadata.json"


@dataclass
class RetrievedGame:
    """Represents a single FAISS search result with metadata and similarity score."""

    rank: int
    score: float
    game: dict[str, Any]
    document: str
    relevant_clues: list[str]

    @property
    def game_name(self) -> str:
        return str(self.game.get("game_name", "Unknown"))


def _compute_file_hash(path: Path) -> str:
    """Compute SHA-256 checksum of a file to detect knowledge base updates."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class GameVectorStore:
    """Manages FAISS index creation, persistence, rebuilding, and cosine search."""

    def __init__(self, index_dir: Path | str = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.index: faiss.Index | None = None
        self.documents: list[GameDocument] = []
        self.model_name: str = ""
        self.kb_hash: str = ""

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.documents) > 0

    @property
    def num_chunks(self) -> int:
        return len(self.documents)

    @property
    def num_games(self) -> int:
        return len({doc.game_id for doc in self.documents})

    def build(
        self,
        games: list[dict[str, Any]],
        embedder: GameEmbedder,
        kb_hash: str = "",
    ) -> None:
        """Create a new FAISS IndexFlatIP from curated game records."""
        docs = prepare_documents(games)
        texts = [doc.text for doc in docs]
        embeddings = embedder.encode_documents(texts)

        if embeddings.ndim != 2 or embeddings.shape[0] != len(docs):
            raise RuntimeError("Embedding shape mismatch while building FAISS index.")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

        self.index = index
        self.documents = docs
        self.model_name = embedder.model_name
        self.kb_hash = kb_hash

    def save(self, index_dir: Path | str | None = None) -> Path:
        """Persist the FAISS index and paired document metadata to disk."""
        if not self.is_ready or self.index is None:
            raise RuntimeError("Cannot save an empty or uninitialized vector store.")

        target_dir = Path(index_dir) if index_dir else self.index_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / INDEX_FILENAME
        meta_path = target_dir / METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))

        payload = {
            "model_name": self.model_name,
            "kb_hash": self.kb_hash,
            "num_games": self.num_games,
            "num_chunks": len(self.documents),
            "dimension": int(self.index.d),
            "records": [
                {
                    "doc_id": doc.doc_id,
                    "game_id": doc.game_id,
                    "chunk_type": doc.chunk_type,
                    "text": doc.text,
                    "metadata": doc.metadata,
                }
                for doc in self.documents
            ],
        }
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        return target_dir

    def load(self, index_dir: Path | str | None = None) -> None:
        """Load a previously saved FAISS index and metadata from disk."""
        target_dir = Path(index_dir) if index_dir else self.index_dir
        index_path = target_dir / INDEX_FILENAME
        meta_path = target_dir / METADATA_FILENAME

        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index files missing in {target_dir}. Rebuild the index first."
            )

        index = faiss.read_index(str(index_path))
        with meta_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        records = payload.get("records", [])
        docs = [
            GameDocument(
                doc_id=int(rec["doc_id"]),
                game_id=int(rec.get("game_id", rec["doc_id"])),
                chunk_type=str(rec.get("chunk_type", "full")),
                text=str(rec["text"]),
                metadata=dict(rec["metadata"]),
            )
            for rec in records
        ]

        if index.ntotal != len(docs):
            raise ValueError(
                f"Corrupted vector store: FAISS has {index.ntotal} vectors "
                f"but metadata has {len(docs)} records."
            )

        self.index = index
        self.documents = docs
        self.model_name = str(payload.get("model_name", ""))
        self.kb_hash = str(payload.get("kb_hash", ""))

    def rebuild(
        self,
        embedder: GameEmbedder,
        kb_path: Path | str = DEFAULT_KB_PATH,
    ) -> int:
        """Force rebuild the FAISS index from the JSON knowledge base and save it."""
        path = Path(kb_path)
        games = load_knowledge_base(path)
        kb_hash = _compute_file_hash(path)
        self.build(games=games, embedder=embedder, kb_hash=kb_hash)
        self.save()
        return self.num_games

    def load_or_build(
        self,
        embedder: GameEmbedder,
        kb_path: Path | str = DEFAULT_KB_PATH,
        force_rebuild: bool = False,
    ) -> bool:
        """Load persisted index if current, otherwise build and save a fresh index.

        Returns True if the index was freshly built, False if loaded from disk.
        """
        path = Path(kb_path)
        current_hash = _compute_file_hash(path)

        if not force_rebuild:
            try:
                self.load()
                if (
                    self.kb_hash == current_hash
                    and self.model_name == embedder.model_name
                    and self.is_ready
                ):
                    return False
            except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError):
                pass

        self.rebuild(embedder=embedder, kb_path=path)
        return True

    def search(
        self,
        query: str,
        embedder: GameEmbedder,
        top_k: int = 5,
    ) -> list[RetrievedGame]:
        """Retrieve the top-k most semantically similar unique games via FAISS cosine search."""
        if not self.is_ready or self.index is None:
            raise RuntimeError("Vector store is not initialized. Call load_or_build() first.")

        query_vec = embedder.encode_query(query)
        target_games = min(max(1, top_k), self.num_games)
        # Fetch enough chunks to guarantee `target_games` unique games after deduplication.
        chunk_k = min(self.num_chunks, max(target_games * 3, 15))
        scores, indices = self.index.search(
            np.ascontiguousarray(query_vec, dtype=np.float32), chunk_k
        )

        best_per_game: dict[int, tuple[float, GameDocument]] = {}
        for doc_idx, raw_score in zip(indices[0], scores[0]):
            if doc_idx < 0 or doc_idx >= self.num_chunks:
                continue
            doc = self.documents[int(doc_idx)]
            cosine_score = float(np.clip(raw_score, -1.0, 1.0))
            existing = best_per_game.get(doc.game_id)
            if existing is None or cosine_score > existing[0]:
                best_per_game[doc.game_id] = (cosine_score, doc)

        sorted_hits = sorted(
            best_per_game.values(), key=lambda pair: pair[0], reverse=True
        )[:target_games]

        results: list[RetrievedGame] = []
        for rank_idx, (cosine_score, doc) in enumerate(sorted_hits, start=1):
            clues = list(doc.metadata.get("distinctive_clues", []))
            ranked_clues = embedder.rank_clues(query, clues, top_n=3)
            relevant_clues = [clue for clue, _ in ranked_clues]

            results.append(
                RetrievedGame(
                    rank=rank_idx,
                    score=cosine_score,
                    game=doc.metadata,
                    document=doc.text,
                    relevant_clues=relevant_clues,
                )
            )

        return results
