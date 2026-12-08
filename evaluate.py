"""Evaluation suite for 'What's That Game Called? 🎲'.

Evaluates FAISS retrieval accuracy (Recall@1, Recall@3, Recall@5, MRR),
relevance of retrieved games, and (when a Gemini API key is configured)
end-to-end RAG identification accuracy and groundedness across 18 test cases.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rag_pipeline import NOT_FOUND_MESSAGE, BoardGameRAGPipeline, resolve_gemini_api_key

RESULTS_JSON_PATH = Path(__file__).resolve().parent / "evaluation_results.json"


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    query: str
    expected_games: list[str]  # Empty list when game is NOT in the knowledge base
    expected_status: str  # "found" | "uncertain" | "not_found"
    notes: str


TEST_CASES: list[EvalCase] = [
    # 1. Exact descriptions (3)
    EvalCase(
        case_id="EXACT-01",
        category="Exact",
        query=(
            "A tabletop game played on a smooth square wooden board with four corner pockets, "
            "9 white coins, 9 black coins, a red Queen, boric powder, and a heavy finger-flicked striker."
        ),
        expected_games=["Carrom"],
        expected_status="found",
        notes="Exact description of Carrom components and rules.",
    ),
    EvalCase(
        case_id="EXACT-02",
        category="Exact",
        query=(
            "A 15x15 crossword board game where players hold 7 wooden letter tiles on racks, "
            "use two blank tiles, and try to hit Double Letter or Triple Word Score squares."
        ),
        expected_games=["Scrabble"],
        expected_status="found",
        notes="Exact description of Scrabble.",
    ),
    EvalCase(
        case_id="EXACT-03",
        category="Exact",
        query=(
            "A shedding card game with 108 red, yellow, green, and blue cards including Skip, "
            "Reverse, Draw Two, and Wild Draw Four where you shout the game's name on your last card."
        ),
        expected_games=["UNO"],
        expected_status="found",
        notes="Exact description of UNO.",
    ),
    # 2. Vague descriptions (3)
    EvalCase(
        case_id="VAGUE-01",
        category="Vague",
        query="A two-player strategy game played on an 8x8 checkered board with light and dark pieces.",
        expected_games=["Chess", "Checkers"],
        expected_status="uncertain",
        notes="Ambiguous between Chess and Checkers.",
    ),
    EvalCase(
        case_id="VAGUE-02",
        category="Vague",
        query="You roll dice and move colored plastic pieces around a board buying properties and charging rent.",
        expected_games=["Monopoly", "Business"],
        expected_status="uncertain",
        notes="Vague property-trading description fitting both Monopoly and Business.",
    ),
    EvalCase(
        case_id="VAGUE-03",
        category="Vague",
        query="A party game where teams try to guess secret words before a sand timer runs out.",
        expected_games=["Pictionary", "Taboo", "Codenames"],
        expected_status="uncertain",
        notes="Vague timed team word party game description.",
    ),
    # 3. Incomplete descriptions (3)
    EvalCase(
        case_id="INCOMPLETE-01",
        category="Incomplete",
        query="People have paper tickets with 15 numbers and shout Jaldi Five or Full House when numbers 1 to 90 are called.",
        expected_games=["Tambola"],
        expected_status="found",
        notes="Incomplete rule snippet clearly pointing to Tambola.",
    ),
    EvalCase(
        case_id="INCOMPLETE-02",
        category="Incomplete",
        query="You drop red and yellow plastic discs from the top into a standing blue slotted grid.",
        expected_games=["Connect 4"],
        expected_status="found",
        notes="Incomplete physical description without mentioning the win condition.",
    ),
    EvalCase(
        case_id="INCOMPLETE-03",
        category="Incomplete",
        query="Four players in two teams try to capture the four 10 cards while keeping trump hidden.",
        expected_games=["Mendicot"],
        expected_status="found",
        notes="Incomplete trick-taking clue unique to Mendicot / Dehla Pakad.",
    ),
    # 4. Conversational descriptions (3)
    EvalCase(
        case_id="CONV-01",
        category="Conversational",
        query=(
            "Wait what's that Diwali card game my cousins always play where everybody only gets 3 cards "
            "and some people bet blind without even peeking at their hand?"
        ),
        expected_games=["Teen Patti"],
        expected_status="found",
        notes="Natural conversational recollection of Teen Patti.",
    ),
    EvalCase(
        case_id="CONV-02",
        category="Conversational",
        query=(
            "When I was a kid we had this board on the back of our Ludo board with numbered boxes up to 100 "
            "where you climb shortcuts up and slide way back down right near square 99!"
        ),
        expected_games=["Snakes and Ladders"],
        expected_status="found",
        notes="Conversational childhood memory of Snakes and Ladders.",
    ),
    EvalCase(
        case_id="CONV-03",
        category="Conversational",
        query=(
            "We played this super tense game at a party where you slowly poke wooden rectangular blocks out "
            "of a tall stack using just one hand and put them on top until it crashes down."
        ),
        expected_games=["Jenga"],
        expected_status="found",
        notes="Conversational description of Jenga.",
    ),
    # 5. Multiple game clues / overlapping mechanics (3)
    EvalCase(
        case_id="MULTI-01",
        category="Multiple Clues",
        query=(
            "An Indian city trading board game using rupee banknotes where you buy Mumbai, Delhi, Petrol Pump, "
            "pay Customs Duty, and place mini plastic houses and hotels."
        ),
        expected_games=["Business"],
        expected_status="found",
        notes="Multiple clues distinguishing Indian Business from Monopoly.",
    ),
    EvalCase(
        case_id="MULTI-02",
        category="Multiple Clues",
        query=(
            "It mixes playing cards and a board: the board itself is a grid of card faces, two-eyed Jacks "
            "are wild, one-eyed Jacks remove an opponent's chip, and corners help you make five in a row."
        ),
        expected_games=["Sequence"],
        expected_status="found",
        notes="Multiple clues combining cards, chips, and 5-in-a-row for Sequence.",
    ),
    EvalCase(
        case_id="MULTI-03",
        category="Multiple Clues",
        query=(
            "A South Indian hinged wooden board with two rows of 7 pits where you scoop tamarind seeds "
            "or cowrie shells counter-clockwise and capture seeds past an empty pit."
        ),
        expected_games=["Pallanguzhi"],
        expected_status="found",
        notes="Multiple clues distinguishing 7-pit Pallanguzhi from 6-pit Mancala.",
    ),
    # 6. Unknown games not in knowledge base (3)
    EvalCase(
        case_id="UNKNOWN-01",
        category="Unknown",
        query=(
            "A 100-player online battle royale video game where you parachute onto an island, loot weapons, "
            "and fight to survive as a shrinking electric storm closes in."
        ),
        expected_games=[],
        expected_status="not_found",
        notes="Video game (PUBG/Fortnite), absent from board/card KB.",
    ),
    EvalCase(
        case_id="UNKNOWN-02",
        category="Unknown",
        query=(
            "An outdoor bat-and-ball team sport with 11 players per side, two sets of three wooden stumps "
            "with bails, a pitch in the middle of an oval grass field, and six-ball overs."
        ),
        expected_games=[],
        expected_status="not_found",
        notes="Outdoor sport (Cricket), absent from board/card KB.",
    ),
    EvalCase(
        case_id="UNKNOWN-03",
        category="Unknown",
        query=(
            "A solo newspaper pencil puzzle on a 9x9 grid split into nine 3x3 boxes where every row, "
            "column, and box must contain digits 1 through 9 without repeats."
        ),
        expected_games=[],
        expected_status="not_found",
        notes="Pencil puzzle (Sudoku), absent from board/card KB.",
    ),
]


def evaluate_retrieval_only(pipeline: BoardGameRAGPipeline) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate FAISS semantic retrieval quality across all 18 test cases."""
    rows: list[dict[str, Any]] = []
    known_cases = 0
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    reciprocal_ranks: list[float] = []

    for case in TEST_CASES:
        retrieved = pipeline.retrieve(case.query, top_k=5)
        retrieved_names = [r.game_name for r in retrieved]
        top1_name = retrieved_names[0] if retrieved_names else ""
        top1_score = retrieved[0].score if retrieved else 0.0

        hit_rank: int | None = None
        if case.expected_games:
            known_cases += 1
            for r in retrieved:
                if r.game_name in case.expected_games:
                    hit_rank = r.rank
                    break
            if hit_rank == 1:
                top1_hits += 1
            if hit_rank is not None and hit_rank <= 3:
                top3_hits += 1
            if hit_rank is not None and hit_rank <= 5:
                top5_hits += 1
            reciprocal_ranks.append(1.0 / hit_rank if hit_rank else 0.0)

        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected": ", ".join(case.expected_games) if case.expected_games else NOT_FOUND_MESSAGE,
                "top1_retrieved": top1_name,
                "top1_score": round(top1_score, 4),
                "top5_retrieved": " | ".join(f"{r.game_name} ({r.score:.3f})" for r in retrieved),
                "hit_rank": hit_rank if case.expected_games else "N/A",
            }
        )

    metrics = {
        "total_cases": len(TEST_CASES),
        "known_game_cases": known_cases,
        "unknown_game_cases": len(TEST_CASES) - known_cases,
        "recall_at_1": round(top1_hits / known_cases, 4) if known_cases else 0.0,
        "recall_at_3": round(top3_hits / known_cases, 4) if known_cases else 0.0,
        "recall_at_5": round(top5_hits / known_cases, 4) if known_cases else 0.0,
        "mrr": round(sum(reciprocal_ranks) / known_cases, 4) if known_cases else 0.0,
    }
    return pd.DataFrame(rows), metrics


def evaluate_full_rag(
    pipeline: BoardGameRAGPipeline,
    api_key: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full retrieval + Gemini evaluation and check identification & groundedness."""
    rows: list[dict[str, Any]] = []
    correct_count = 0
    grounded_count = 0

    for case in TEST_CASES:
        resp = pipeline.identify_game(case.query, api_key=api_key)
        retrieved_names = [r.game_name for r in resp.retrieved_games]

        if case.expected_status == "not_found":
            is_correct = resp.status == "not_found" or NOT_FOUND_MESSAGE.lower() in resp.predicted_game.lower()
            is_grounded = is_correct
        elif case.expected_status == "uncertain":
            # Accept either "uncertain" or predicting one of the valid ambiguous targets
            is_correct = (resp.status == "uncertain") or (resp.predicted_game in case.expected_games)
            is_grounded = resp.llm_used and (
                resp.status == "uncertain" or resp.predicted_game in retrieved_names
            )
        else:
            is_correct = resp.predicted_game in case.expected_games
            is_grounded = resp.llm_used and (resp.predicted_game in retrieved_names)

        if is_correct:
            correct_count += 1
        if is_grounded:
            grounded_count += 1

        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_status": case.expected_status,
                "expected": ", ".join(case.expected_games) if case.expected_games else NOT_FOUND_MESSAGE,
                "predicted_game": resp.predicted_game,
                "actual_status": resp.status,
                "confidence": resp.confidence,
                "correct": is_correct,
                "grounded": is_grounded,
                "explanation": resp.explanation,
            }
        )

    metrics = {
        "llm_cases_evaluated": len(TEST_CASES),
        "identification_accuracy": round(correct_count / len(TEST_CASES), 4),
        "groundedness_rate": round(grounded_count / len(TEST_CASES), 4),
    }
    return pd.DataFrame(rows), metrics


def main() -> None:
    pipeline = BoardGameRAGPipeline()
    retrieval_df, retrieval_metrics = evaluate_retrieval_only(pipeline)

    print("=== FAISS RETRIEVAL EVALUATION (18 TEST CASES) ===")
    print(json.dumps(retrieval_metrics, indent=2))
    print("\nPer-case retrieval summary:")
    print(retrieval_df[["case_id", "category", "expected", "top1_retrieved", "top1_score", "hit_rank"]].to_string(index=False))

    output_payload: dict[str, Any] = {
        "retrieval_metrics": retrieval_metrics,
        "retrieval_results": retrieval_df.to_dict(orient="records"),
        "rag_llm_metrics": None,
        "rag_llm_results": None,
    }

    api_key = resolve_gemini_api_key()
    if api_key:
        rag_df, rag_metrics = evaluate_full_rag(pipeline, api_key=api_key)
        output_payload["rag_llm_metrics"] = rag_metrics
        output_payload["rag_llm_results"] = rag_df.to_dict(orient="records")
        print("\n=== GEMINI END-TO-END RAG EVALUATION ===")
        print(json.dumps(rag_metrics, indent=2))
        print(rag_df[["case_id", "category", "expected", "predicted_game", "actual_status", "correct", "grounded"]].to_string(index=False))
    else:
        print(
            "\n[Note] No GEMINI_API_KEY / GOOGLE_API_KEY detected in environment; "
            "skipped live Gemini LLM evaluation. Set GEMINI_API_KEY and re-run `python3 evaluate.py`."
        )

    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(output_payload, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved detailed evaluation report to {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
