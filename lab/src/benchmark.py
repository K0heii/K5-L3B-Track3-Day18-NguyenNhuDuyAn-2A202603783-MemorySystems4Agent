from __future__ import annotations

from dataclasses import dataclass, replace
import argparse
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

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


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    folded_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in folded_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    score = 1.0
    folded_answer = _norm(stripped)

    if expected:
        hits = sum(1 for item in expected if _norm(item) in folded_answer)
        score += 3.0 * (hits / len(expected))

    if 15 <= len(stripped) <= 500:
        score += 0.5
    if not any(phrase in folded_answer for phrase in ("chưa có thông tin", "không biết")):
        score += 0.5

    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_sizes = {uid: agent.memory_file_size(uid) for uid in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv["id"]

        train_thread = f"{conv_id}__train_{conv_idx}"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv["recall_questions"]):
            recall_thread = f"{conv_id}__recall_{conv_idx}_{q_idx}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in threads)
    compactions = sum(agent.compaction_count(t) for t in threads)
    memory_growth_bytes = sum(agent.memory_file_size(u) - initial_sizes[u] for u in users)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(
        table_data,
        headers=headers,
        tablefmt="github",
        floatfmt=("", "", "", ".2f", ".2f", "", ""),
    )


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    total_turns = sum(len(c["turns"]) for c in conversations)
    total_recalls = sum(len(c["recall_questions"]) for c in conversations)
    header = f"## {title} ({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions)"
    return f"{header}\n\n{format_rows(rows)}"


def _run_live_demo(base_config) -> str:
    if not base_config.live_mode:
        raise RuntimeError(
            "Live mode chưa bật. Đặt LLM_PROVIDER=openrouter, LLM_MODEL=..., "
            "OPENROUTER_API_KEY=... và bỏ LAB_FORCE_OFFLINE."
        )

    mini_suite = [
        {
            "id": "live-demo-01",
            "user_id": "demo_user",
            "turns": [
                "Chào bạn, mình tên là Minh Anh, hiện ở Đà Nẵng và làm backend engineer.",
                "Mình đính chính nhé: mình không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế và làm MLOps engineer.",
                "Hà Nội chỉ là nơi đi họp, mình không sống ở đó. Mình thích trả lời ngắn gọn và thích uống cà phê sữa đá.",
            ],
            "recall_questions": [
                {
                    "question": "Sang phiên mới rồi, nhắc lại tên, nơi ở hiện tại và nghề nghiệp hiện tại của mình.",
                    "expected_contains": ["Minh Anh", "Huế", "MLOps engineer"],
                },
                {
                    "question": "Đồ uống yêu thích của mình là gì?",
                    "expected_contains": ["cà phê sữa đá"],
                },
            ],
        }
    ]

    with tempfile.TemporaryDirectory(prefix="day18_live_") as tmp_dir:
        cfg_off = replace(base_config, state_dir=Path(tmp_dir) / "offline")
        cfg_live = replace(base_config, state_dir=Path(tmp_dir) / "live")
        rows = [
            run_agent_benchmark("Baseline (offline)", BaselineAgent(cfg_off, force_offline=True), mini_suite, cfg_off),
            run_agent_benchmark("Advanced (offline)", AdvancedAgent(cfg_off, force_offline=True), mini_suite, cfg_off),
            run_agent_benchmark("Baseline (live)", BaselineAgent(cfg_live, force_offline=False), mini_suite, cfg_live),
            run_agent_benchmark("Advanced (live)", AdvancedAgent(cfg_live, force_offline=False), mini_suite, cfg_live),
        ]

    header = (
        f"## Bonus B3 — Offline vs Live Comparison "
        f"(provider={base_config.model.provider}, model={base_config.model.model_name}, api_key=REDACTED)"
    )
    return f"{header}\n\n{format_rows(rows)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Day18 Memory Systems Benchmark")
    parser.add_argument(
        "--live-demo",
        action="store_true",
        help="Run optional Bonus B3 offline-vs-live comparison (requires live provider credentials).",
    )
    args = parser.parse_args()

    config = load_config(Path(__file__).resolve().parents[2])
    if args.live_demo:
        print(_run_live_demo(config))
        return

    suites = (
        ("Standard Benchmark", config.data_dir / "conversations.json"),
        ("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json"),
    )
    sections = [_run_suite(title, path, config) for title, path in suites]
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
