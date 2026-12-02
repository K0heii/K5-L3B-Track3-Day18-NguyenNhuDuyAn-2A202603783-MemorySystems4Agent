from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    FactTrace,
    MemoryDecayPolicy,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text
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

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_policy: MemoryDecayPolicy | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_policy = decay_policy
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.user_turns: dict[str, int] = {}
        self.fact_traces: dict[str, dict[str, FactTrace]] = {}
        self.last_pruned_facts: dict[str, list[str]] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _update_memory_with_policy(self, user_id: str, message: str) -> dict[str, str]:
        turn = self.user_turns.get(user_id, 0) + 1
        self.user_turns[user_id] = turn

        scored = extract_profile_updates_with_confidence(message)
        accepted = {
            k: v
            for k, (v, conf) in scored.items()
            if conf >= self.config.confidence_threshold
        }
        if accepted:
            self.profile_store.upsert_facts(user_id, accepted)
            if self.decay_policy is not None:
                traces = self.fact_traces.setdefault(user_id, {})
                for key in accepted:
                    conf = scored[key][1]
                    if key in traces:
                        traces[key].last_seen_turn = turn
                        traces[key].confidence = max(traces[key].confidence, conf)
                        traces[key].hits += 1
                    else:
                        traces[key] = FactTrace(last_seen_turn=turn, confidence=conf, hits=1)

        if self.decay_policy is not None:
            traces = self.fact_traces.setdefault(user_id, {})
            pruned = self.profile_store.prune_stale_facts(user_id, traces, turn, self.decay_policy)
            self.last_pruned_facts[user_id] = pruned
        return accepted

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        accepted = self._update_memory_with_policy(user_id, message)

        self.compact_memory.append(thread_id, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        response_text = self._offline_response(user_id, thread_id, message, accepted=accepted)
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

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        accepted: dict[str, str] | None = None,
    ) -> str:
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

        if accepted if accepted is not None else extract_profile_updates(
            normalized, min_confidence=self.config.confidence_threshold
        ):
            return "Mình đã cập nhật thông tin vào hồ sơ của bạn."
        return "Mình đã ghi nhận nội dung trong phiên hiện tại."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        self._update_memory_with_policy(user_id, message)
        self.compact_memory.append(thread_id, "user", message)

        profile_text = self.profile_store.read_text(user_id).strip()
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx["summary"]).strip()
        recent_messages = ctx["messages"]

        system_parts = [
            "Bạn là trợ lý hội thoại tiếng Việt có bộ nhớ dài hạn. "
            "Trả lời ngắn gọn, chính xác dựa trên hồ sơ người dùng hiện hành bên dưới; "
            "không lặp lại thông tin cũ đã đính chính hoặc thông tin nhiễu."
        ]
        if profile_text:
            system_parts.append(f"[Hồ sơ người dùng hiện hành]\n{profile_text}")
        if summary:
            system_parts.append(f"[Tóm tắt lịch sử đã nén]\n{summary}")

        lc_messages = [SystemMessage(content="\n\n".join(system_parts))]
        for item in recent_messages:
            if item["role"] == "user":
                lc_messages.append(HumanMessage(content=item["content"]))
            else:
                lc_messages.append(AIMessage(content=item["content"]))

        ai_msg = self.langchain_agent.invoke(lc_messages)
        response_text = message_text(ai_msg).strip() or "Mình chưa có phản hồi."
        self.compact_memory.append(thread_id, "assistant", response_text)

        usage_prompt = input_tokens_from_usage([ai_msg])
        turn_prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
