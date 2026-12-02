from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text

_FIELD_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên|là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|nơi mình|đang ở|còn ở|sống ở|đang sống)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề|công việc|làm nghề)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|trả lời như thế nào)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:mối quan tâm|quan tâm|sở thích)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|món ruột)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi con gì|thú cưng|nuôi gì|con gì)\b", re.IGNORECASE)),
)

_RECALL_INTENT = re.compile(
    r"(?:\?|\b(?:là gì|ở đâu|tên gì|con gì|nghề gì|như thế nào|nhắc lại|tóm tắt|"
    r"có biết|đâu mới là|bạn thử nhớ lại|phải không)\b)",
    re.IGNORECASE,
)


def _detect_requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    fields: list[str] = []
    for key, pattern in _FIELD_QUERY_PATTERNS:
        if pattern.search(text):
            fields.append(key)
    if not fields and re.search(r"\b(?:tóm tắt|mô tả|nhắc lại)\b", text, re.IGNORECASE):
        return list(PROFILE_FIELDS.keys())
    return fields


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx["summary"])
        messages = ctx["messages"]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _load_user_facts(self, user_id: str) -> dict[str, str]:
        facts = self.profile_store.read_facts(user_id)
        if facts:
            return facts
        raw = self.profile_store.read_text(user_id)
        return extract_profile_updates(raw) if raw.strip() else {}

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        normalized = normalize_text(message)
        facts = self._load_user_facts(user_id)

        if _RECALL_INTENT.search(normalized):
            requested = _detect_requested_fields(normalized)
            items = [
                f"{PROFILE_FIELDS[k]}: {facts[k]}"
                for k in requested
                if k in facts
            ]
            if items:
                use_bullets = "bullet" in facts.get("response_style", "").casefold()
                if use_bullets and len(items) > 1:
                    return "\n".join(f"- {item}" for item in items)
                return "; ".join(items) + "."
            return "Mình chưa có thông tin đó trong hồ sơ của bạn."

        if extract_profile_updates(normalized):
            return "Mình đã cập nhật thông tin vào hồ sơ của bạn."
        return "Mình đã ghi nhận nội dung trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
