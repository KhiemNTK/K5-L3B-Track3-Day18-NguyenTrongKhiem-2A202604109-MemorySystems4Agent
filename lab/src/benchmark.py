from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """TODO CP4: read JSON conversations from disk."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def _matched_expected_count(answer: str, expected: list[str]) -> int:
    normalized_answer = unicodedata.normalize("NFC", answer or "").casefold()
    return sum(
        unicodedata.normalize("NFC", fact).casefold() in normalized_answer
        for fact in expected
    )


def recall_points(answer: str, expected: list[str]) -> float:
    """TODO CP4: return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0

    matched = _matched_expected_count(answer, expected)
    if matched == 0:
        return 0.0
    return 1.0 if matched == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """TODO CP4: add a lightweight quality score for offline mode.

    Score 5 times the fraction of expected substrings found in the response.
    """

    if not expected:
        return 0.0

    return 5.0 * _matched_expected_count(answer, expected) / len(expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    user_ids = {conversation["user_id"] for conversation in conversations}
    initial_memory_size = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    thread_ids: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread_id = f"train:{conversation_index}:{conversation['id']}"
        thread_ids.add(training_thread_id)

        for message in conversation["turns"]:
            agent.reply(user_id, training_thread_id, message)

        for recall_index, recall_question in enumerate(conversation["recall_questions"]):
            recall_thread_id = f"recall:{conversation_index}:{recall_index}"
            thread_ids.add(recall_thread_id)
            result = agent.reply(user_id, recall_thread_id, recall_question["question"])
            answer = result.get("response", "")
            if not isinstance(answer, str):
                answer = ""
            expected = recall_question["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    final_memory_size = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=final_memory_size - initial_memory_size,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """TODO CP4: print a markdown table or tabulated output."""

    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    values = [
        (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        for row in rows
    ]
    widths = [
        max([len(headers[index]), *(len(row[index]) for row in values)])
        for index in range(len(headers))
    ]
    header = "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in values
    ]
    return "\n".join((header, separator, *body))


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    # TODO CP4:
    # - load both datasets from root/lab/raw-data
    # - use tempfile.TemporaryDirectory and dataclasses.replace for isolated suite state
    # - initialize baseline and advanced agents with force_offline=True
    # - run benchmarks
    # - print comparison tables
    data_dir = config.data_dir
    suites = (
        ("Standard benchmark", data_dir / "conversations.json"),
        ("Long-context stress benchmark", data_dir / "advanced_long_context.json"),
    )
    agent_types = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))

    for suite_name, data_path in suites:
        conversations = load_conversations(data_path)
        rows: list[BenchmarkRow] = []
        for agent_name, agent_type in agent_types:
            with TemporaryDirectory(prefix="day18-benchmark-") as state_dir:
                suite_config = replace(config, state_dir=Path(state_dir))
                agent = agent_type(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))
        print(f"## {suite_name}\n")
        print(format_rows(rows))


if __name__ == "__main__":
    main()
