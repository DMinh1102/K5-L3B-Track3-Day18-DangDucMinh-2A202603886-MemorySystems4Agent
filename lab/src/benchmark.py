from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected substrings appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5].

    Formula:
    - Recall component: 3.5 * recall_points(answer, expected)  [0.0 .. 3.5]
    - Non-empty response: +0.5 if answer.strip() is non-empty
    - Concise & informative length (5 <= len <= 300): +0.5
    - Full recall completeness bonus: +0.5 if recall_points == 1.0
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    rec = recall_points(stripped, expected)
    score = 3.5 * rec
    score += 0.5
    if 5 <= len(stripped) <= 300:
        score += 0.5
    if rec == 1.0:
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config: LabConfig) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified protocol."""

    initial_mem_by_user: dict[str, int] = {}
    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        if user_id not in initial_mem_by_user:
            initial_mem_by_user[user_id] = agent.memory_file_size(user_id)

        train_thread = f"train::{conv['id']}::{len(all_threads)}"
        all_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall::{conv['id']}::{idx}::{len(all_threads)}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = result["response"]
            expected = rq.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in all_threads)
    compactions = sum(agent.compaction_count(t) for t in all_threads)
    memory_growth_bytes = sum(
        agent.memory_file_size(u) - initial_mem_by_user[u] for u in initial_mem_by_user
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table."""

    headers = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [headers, sep]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | "
            f"{r.recall_score:.2f} | {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    with tempfile.TemporaryDirectory() as tmp_base, tempfile.TemporaryDirectory() as tmp_adv:
        cfg_base = replace(base_config, state_dir=Path(tmp_base))
        cfg_adv = replace(base_config, state_dir=Path(tmp_adv))

        baseline = BaselineAgent(cfg_base, force_offline=True)
        advanced = AdvancedAgent(cfg_adv, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, cfg_base),
            run_agent_benchmark("Advanced", advanced, conversations, cfg_adv),
        ]
        return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (10 conversations, 101 turns, 14 recall questions)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)", stress, config))


if __name__ == "__main__":
    main()
