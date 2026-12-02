from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text
from vi_text import normalize_text

_RECALL_FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên|là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|đang ở|còn ở|sống ở)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề|công việc|làm nghề)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|trả lời như thế nào)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:mối quan tâm|quan tâm|sở thích)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|món ruột|ăn)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi con gì|thú cưng|nuôi gì|con gì)\b", re.IGNORECASE)),
)

_QUESTION_INTENT = re.compile(
    r"(?:\?|\b(?:là gì|ở đâu|tên gì|con gì|nghề gì|như thế nào|nhắc lại|tóm tắt|"
    r"có biết|đâu mới là|bạn thử nhớ lại|phải không)\b)",
    re.IGNORECASE,
)


def _requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    fields: list[str] = []
    for key, pattern in _RECALL_FIELD_PATTERNS:
        if pattern.search(text):
            fields.append(key)
    if not fields and re.search(r"\b(?:tóm tắt|mô tả|nhắc lại)\b", text, re.IGNORECASE):
        return list(PROFILE_FIELDS.keys())
    return fields


def _collect_thread_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    """Extract facts strictly from prior user turns inside the current thread."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(msg.get("content", ""))
        facts.update(updates)
    return facts


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return response and update per-thread token accounting."""

        _ = user_id  # Baseline intentionally does not persist or share memory by user_id.
        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        prior_messages = list(session.messages)
        session.messages.append({"role": "user", "content": message})

        # Baseline re-processes the entire conversation history of this thread on every turn.
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        response_text = self._generate_offline_reply(prior_messages, message)
        session.messages.append({"role": "assistant", "content": response_text})

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        session.token_usage += turn_agent_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _generate_offline_reply(self, prior_messages: list[dict[str, str]], message: str) -> str:
        normalized = normalize_text(message)
        if _QUESTION_INTENT.search(normalized):
            requested = _requested_fields(normalized)
            thread_facts = _collect_thread_facts(prior_messages)
            matched = [
                f"{PROFILE_FIELDS[k]}: {thread_facts[k]}"
                for k in requested
                if k in thread_facts
            ]
            if matched:
                return "Trong phiên hiện tại, bạn có nhắc: " + "; ".join(matched) + "."
            return "Mình chưa có thông tin này trong phiên hội thoại hiện tại."
        return "Mình đã ghi nhận nội dung bạn chia sẻ trong phiên này."

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        lc_messages = [
            SystemMessage(
                content=(
                    "Bạn là trợ lý hội thoại tiếng Việt ngắn gọn. "
                    "Chỉ dùng thông tin có trong phiên trò chuyện hiện tại; nếu người dùng hỏi "
                    "thông tin chưa được nhắc trong phiên này, hãy nói rõ là bạn chưa có thông tin."
                )
            )
        ]
        for item in session.messages:
            if item["role"] == "user":
                lc_messages.append(HumanMessage(content=item["content"]))
            else:
                lc_messages.append(AIMessage(content=item["content"]))

        ai_msg = self.langchain_agent.invoke(lc_messages)
        response_text = message_text(ai_msg).strip() or "Mình chưa có phản hồi."
        session.messages.append({"role": "assistant", "content": response_text})

        usage_prompt = input_tokens_from_usage([ai_msg])
        turn_prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages[:-1])
        )
        session.prompt_tokens_processed += turn_prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
