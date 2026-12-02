from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {
    unicodedata.normalize("NFC", label).casefold(): key
    for key, label in PROFILE_FIELDS.items()
}

_UNSAFE_USER_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

_QUESTION_CUES = re.compile(
    r"(?:\b(?:là gì|ở đâu|tên gì|con gì|nghề gì|như thế nào|phải không|đúng không|hay không|"
    r"đâu mới là|bạn thử nhớ lại|nhắc lại giúp mình|nhắc lại style|bạn có biết)\b|"
    r"\bcó\s+(?:biết|sống|ở|làm|nuôi|thích)\b.*\bkhông\b)",
    re.IGNORECASE,
)

_LOCATION_NEGATION_CUES = re.compile(
    r"(?:không\s+còn\s+ở|không\s+sống\s+ở|không\s+ở\s+|chứ\s+không\s+còn|"
    r"không\s+phải\s+nơi\s+ở|chỉ\s+là\s+nơi|đi\s+họp|bay\s+ra\s+họp|công\s+tác|"
    r"du\s+lịch|ghé\s+thăm|ví\s+dụ\s+cũ|đừng\s+lấy|trước\s+đó\s+có\s+nhắc|"
    r"lúc\s+đầu\s+(?:mình|tôi|em)\s+nói|nếu\s+ai\s+đó\s+nhắc|nếu\s+sau\s+này)",
    re.IGNORECASE,
)

_LOCATION_POSITIVE_CUES = re.compile(
    r"(?:đang\s+sống\s+ở|chuyển\s+sang\s+sống\s+ở|chuyển\s+sang\s+ở|chuyển\s+(?:về|đến|tới)|"
    r"sống\s+ở|đang\s+ở|hiện\s+(?:tại\s+)?(?:đang\s+)?ở|vẫn\s+(?:đang\s+)?ở|"
    r"(?:mình|tôi|em)\s+ở|nơi\s+ở(?:\s+hiện\s+tại)?\s+(?:của\s+(?:mình|tôi|em)\s+)?là|"
    r"(?:đang\s+)?làm\s+việc\s+ở)",
    re.IGNORECASE,
)

_PROFESSION_NOISE_CUES = re.compile(
    r"(?:chỉ\s+là\s+câu\s+đùa|đùa\s+với|nói\s+đùa|không\s+còn\s+làm|không\s+còn\s+là|"
    r"đừng\s+nói|thông\s+tin\s+cũ|rất\s+giống\s+case|ví\s+dụ\s+gắn\s+với|"
    r"nếu\s+ai\s+đó\s+nhắc|nếu\s+nhắc\s+lại)",
    re.IGNORECASE,
)

_STYLE_KEYWORDS = (
    ("ngắn gọn", ("ngắn gọn",)),
    ("ngắn", ("câu trả lời ngắn", "trả lời ngắn", "gọn")),
    ("rõ ý", ("rõ ý",)),
    ("3 bullet", ("3 bullet", "ba bullet")),
    ("bullet ngắn", ("bullet ngắn", "có bullet")),
    ("có cấu trúc", ("có cấu trúc",)),
    ("có ví dụ thực tế", ("ví dụ thực tế",)),
    ("có ví dụ thực chiến", ("ví dụ thực chiến",)),
    ("so sánh trade-off", ("trade-off",)),
    ("định lượng / số liệu", ("định lượng", "số liệu minh họa")),
)

_CLAUSE_SPLIT = re.compile(r"\s*[,;]\s*|\s+(?=(?:nhưng|chứ|dù|mặc dù)\b)", re.IGNORECASE)

_UNCERTAINTY_CUES = re.compile(
    r"(?:\b(?:có\s+thể\s+(?:mình|tôi|em)\s+sẽ|có\s+lẽ|chắc\s+là|hình\s+như|nghe\s+nói|"
    r"đang\s+tính|dự\s+định|tính\s+chuyển|chưa\s+chắc|tạm\s+đoán|phỏng\s+đoán)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryDecayPolicy:
    """Controlled decay parameters for aging out stale profile facts."""

    half_life_turns: float = 10.0
    min_strength: float = 0.35
    reinforce_boost: float = 0.5


@dataclass
class FactTrace:
    last_seen_turn: int
    confidence: float = 0.95
    hits: int = 1

    def strength_at(self, current_turn: int, policy: MemoryDecayPolicy) -> float:
        age = max(0, current_turn - self.last_seen_turn)
        effective_half_life = max(1.0, policy.half_life_turns * (1.0 + policy.reinforce_boost * (self.hits - 1)))
        return self.confidence * (0.5 ** (age / effective_half_life))


def _norm_fold(text: str) -> str:
    return normalize_text(text).casefold()


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator shared across agents."""

    if not text:
        return 0
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        cleaned = user_id.strip()
        if not cleaned or cleaned in {".", ".."} or ".." in cleaned:
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        if _UNSAFE_USER_CHARS.search(cleaned):
            raise ValueError(f"Unsafe characters in user_id: {user_id!r}")
        if Path(cleaned).is_absolute():
            raise ValueError(f"Absolute path is not allowed for user_id: {user_id!r}")

        base = self.root_dir.resolve()
        candidate = (base / cleaned / "User.md").resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return self.root_dir / cleaned / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        path = self.path_for(user_id)
        if not search_text or not path.exists():
            return False
        content = path.read_text(encoding="utf-8")
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured facts from `User.md`."""

        text = self.read_text(user_id)
        if not text.strip():
            return {}
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*(.+?)\*\*:\s*(.+?)\s*$", line)
            if not match:
                continue
            label, value = match.group(1).strip(), match.group(2).strip()
            key = _LABEL_TO_FIELD.get(_norm_fold(label), label)
            if value:
                facts[key] = value
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted updates into `User.md`, overwriting corrected facts."""

        facts = self.read_facts(user_id)
        for key, raw_value in updates.items():
            value = normalize_text(raw_value)
            if not value:
                continue
            if key in {"response_style", "interests"} and key in facts:
                facts[key] = _merge_list_field(facts[key], value)
            else:
                facts[key] = value
        content = format_profile_markdown(user_id, facts)
        return self.write_text(user_id, content)

    def prune_stale_facts(
        self,
        user_id: str,
        traces: dict[str, FactTrace],
        current_turn: int,
        policy: MemoryDecayPolicy,
    ) -> list[str]:
        """Remove facts whose decayed strength falls below `policy.min_strength`."""

        facts = self.read_facts(user_id)
        if not facts:
            return []
        pruned: list[str] = []
        for key in list(facts.keys()):
            trace = traces.get(key)
            if trace is None:
                continue
            if trace.strength_at(current_turn, policy) < policy.min_strength:
                facts.pop(key, None)
                traces.pop(key, None)
                pruned.append(key)
        if pruned:
            self.write_text(user_id, format_profile_markdown(user_id, facts))
        return pruned


def format_profile_markdown(user_id: str, facts: dict[str, str]) -> str:
    """Render structured user facts into clean, readable Markdown."""

    lines = [f"# User Profile: {normalize_text(user_id)}", ""]
    ordered_keys = list(PROFILE_FIELDS.keys()) + sorted(
        k for k in facts.keys() if k not in PROFILE_FIELDS
    )
    for key in ordered_keys:
        if key in facts and facts[key].strip():
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- **{label}**: {facts[key].strip()}")
    return "\n".join(lines) + "\n"


def _merge_list_field(existing: str, incoming: str) -> str:
    """Merge comma-separated preference items without duplicates."""

    parts: list[str] = []
    seen: set[str] = set()
    for chunk in (existing, incoming):
        for item in re.split(r"\s*,\s*", chunk):
            cleaned = normalize_text(item).strip(" .;")
            if not cleaned:
                continue
            folded = cleaned.casefold()
            if folded in seen:
                continue
            # Avoid keeping a weaker duplicate if a more specific item already exists
            if any(folded in prev for prev in seen):
                continue
            # Replace weaker existing item if incoming is strictly more specific
            parts = [p for p in parts if p.casefold() not in folded]
            seen = {p.casefold() for p in parts}
            parts.append(cleaned)
            seen.add(folded)
    return ", ".join(parts)


def _is_question_sentence(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    if _QUESTION_CUES.search(s):
        return True
    return False


def _clean_tail(value: str) -> str:
    cleaned = normalize_text(value).strip(" .,;:!?\"'()")
    cleaned = re.sub(
        r"\s+(?:nhé|nha|ạ|nhỉ|chứ\b.*|vì\b.*|để\b.*|không\s+đổi|như\s+cũ|nữa)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,;:!?")
    return cleaned


def _extract_name(sentence: str) -> str | None:
    if re.search(r"\b(?:corgi|chó|mèo|thú\s+cưng|bé|con)\b.*\btên\b", sentence, re.IGNORECASE):
        return None
    patterns = (
        r"(?i:mình|tôi|em)\s+(?i:tên)\s+(?:(?i:là)\s+)?([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        r"(?i:tên)\s+(?:(?i:của)\s+)?(?i:mình|tôi|em)\s+(?i:là)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        r"(?:^|[,:;]\s*)(?i:tên)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]+(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]+){0,3})(?=[,.;]|\s+(?i:nghề|hiện|ở|và)\b|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence)
        if not match:
            continue
        candidate = _clean_tail(match.group(1))
        # Remove trailing Vietnamese sentence connectors if accidentally captured
        candidate = re.sub(
            r"\s+(?:hiện|đang|ở|là|và|nhé|ạ)$", "", candidate, flags=re.IGNORECASE
        ).strip()
        if candidate and _norm_fold(candidate) not in {"gì", "nào", "ai", "là gì"}:
            return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    # Explicit transition: "từ <LocA> sang <LocB>"
    transition = re.search(r"từ\s+([^,.;!?]+?)\s+sang\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    if transition and not _LOCATION_NEGATION_CUES.search(sentence):
        locs_after = find_known_locations(transition.group(2))
        if locs_after:
            return locs_after[0][0]

    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]
    extracted: str | None = None
    for clause in clauses:
        if _LOCATION_NEGATION_CUES.search(clause):
            continue
        if not _LOCATION_POSITIVE_CUES.search(clause):
            continue
        known = find_known_locations(clause)
        if known:
            # Prefer the location appearing right after the positive residence cue
            cue_matches = list(_LOCATION_POSITIVE_CUES.finditer(clause))
            cue_end = cue_matches[-1].end()
            after_cue = [loc for loc, pos in known if pos >= cue_end - 2]
            extracted = after_cue[0] if after_cue else known[-1][0]
            continue

        # Fallback for locations outside KNOWN_LOCATIONS with strong residence phrasing
        fallback = re.search(
            r"(?i:đang\s+sống\s+ở|chuyển\s+sang\s+sống\s+ở|sống\s+ở|nơi\s+ở\s+hiện\s+tại\s+là)\s+"
            r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
            clause,
        )
        if fallback:
            extracted = _clean_tail(fallback.group(1))
    return extracted


def _extract_profession(sentence: str) -> str | None:
    if re.search(r"(?:chỉ\s+là\s+câu\s+đùa|đùa\s+với|nói\s+đùa)", sentence, re.IGNORECASE):
        # Only inspect clauses after the joke if the same sentence reaffirms the real job
        clauses = [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]
    else:
        clauses = [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]

    patterns = (
        r"nghề(?:\s+nghiệp)?(?:\s+(?:hiện\s+tại|mới))?(?:\s+của\s+(?:mình|tôi|em))?\s+"
        r"(?:thì\s+)?(?:vẫn\s+là|hiện\s+là|là)\s+([^,.;!?]+)",
        r"(?:giờ\s+)?(?:(?:mình|tôi|em)\s+)?(?:đã\s+)?chuyển\s+sang\s+(?:làm\s+)?"
        r"(?!sống\b|ở\b)([^,.;!?]+)",
        r"(?:(?:mình|tôi|em)\s+)?(?:đang\s+làm|làm\s+nghề|làm)\s+"
        r"(?!việc\b|sạch\b|cái\b|bài\b|lại\b|gì\b|sao\b|được\b|tốt\b|đúng\b|sai\b|"
        r"như\b|cho\b|nó\b|người\b|nơi\b|quá\b|mất\b|đẹp\b|hỏng\b|xong\b|thêm\b|từ\b)([^,.;!?]+)",
        r"(?:^|[,:;]\s*)nghề\s+(?!nghiệp\b|cũ\b|mới\b|gì\b|hiện\b|của\b|này\b|đó\b)([^,.;!?]+)",
    )

    extracted: str | None = None
    for clause in clauses:
        if _PROFESSION_NOISE_CUES.search(clause):
            continue
        for pattern in patterns:
            match = re.search(pattern, clause, re.IGNORECASE)
            if not match:
                continue
            raw = match.group(1)
            raw = re.split(
                r"\s+(?:cho|tại|ở|với|và|nhưng|chứ|để|nên|nữa|nhé|nha|ạ)\b",
                raw,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            candidate = _clean_tail(raw)
            words = candidate.split()
            if not candidate or len(words) > 5 or len(candidate) < 2:
                continue
            folded = _norm_fold(candidate)
            if any(bad in folded for bad in ("user.md", "benchmark", "đùa", "gì", "thông tin")):
                continue
            extracted = candidate
            break
    return extracted


def _extract_response_style(sentence: str) -> str | None:
    folded = _norm_fold(sentence)
    style_context = re.search(
        r"(?:trả\s+lời|style|cách\s+giải\s+thích|khi\s+giải\s+thích|cách\s+trình\s+bày|"
        r"bullet|trade-off|ví\s+dụ\s+thực|ngắn\s+gọn)",
        folded,
    )
    if not style_context:
        return None
    # Ignore meta statements about style without specifying actual traits
    if re.search(r"(?:thông\s+tin\s+ổn\s+định\s+gồm|hỏi\s+lại\s+về|nhớ\s+luôn\s+style)", folded):
        return None

    found: list[str] = []
    for canonical, triggers in _STYLE_KEYWORDS:
        if any(t in folded for t in triggers):
            found.append(canonical)
    if not found:
        return None
    return _merge_list_field("", ", ".join(found))


def _extract_interests(sentence: str) -> str | None:
    folded = _norm_fold(sentence)
    if re.search(r"không\s+thích", folded):
        return None
    patterns = (
        r"quan\s+tâm(?:\s+nhiều|\s+nhất)?\s+(?:đến|tới)\s+([^.;!?]+)",
        r"(?:dài\s+hạn:\s*)?(?:mình|tôi|em)\s+(?:vẫn\s+|còn\s+)?thích\s+"
        r"(?!câu\s+trả\s+lời|cách\s+giải\s+thích|kiểu\s+trả\s+lời|style|tin\s+này|kiểu\s+khái\s+quát|"
        r"các\s+câu\s+trả\s+lời|so\s+sánh|markdown|ăn\b|uống\b)([^.;!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        # Drop trailing non-interest clauses such as style descriptions or favorite drink
        raw = re.split(
            r"\s+(?:và\s+cách\s+(?:giải\s+thích|trình\s+bày)|và\s+cà\s+phê|vì\b|nên\b)",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        parts = [
            _clean_tail(p)
            for p in re.split(r"\s*,\s*|\s+và\s+", raw, flags=re.IGNORECASE)
            if _clean_tail(p)
        ]
        # Keep concise topic phrases (<= 6 words each)
        kept = [p for p in parts if 1 <= len(p.split()) <= 6]
        if kept:
            return ", ".join(kept)
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    patterns = (
        r"(?:đồ|thức)\s+uống\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^,.;!?]+)",
        r"(?:mình|tôi|em)\s+(?:vẫn\s+)?thích\s+uống\s+([^,.;!?]+)",
        r"(?:mình|tôi|em)\s+vẫn\s+uống\s+([^,.;!?]+?)(?:\s+như\s+cũ|\s+nhưng|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            value = _clean_tail(match.group(1))
            if value:
                return value
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    patterns = (
        r"món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^,.;!?]+)",
        r"món\s+ruột(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^,.;!?]+)",
        r"(?:mình|tôi|em)\s+thích\s+ăn\s+([^,.;!?]+)",
        r"ăn\s+([^,.;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            value = _clean_tail(match.group(1))
            if value:
                return value
    return None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(
        r"(?:mình|tôi|em)\s+nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^,.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if match:
        value = _clean_tail(match.group(1))
        if value:
            return value
    return None


def _sentence_confidence(sentence: str) -> float:
    if _UNCERTAINTY_CUES.search(sentence):
        return 0.45
    return 0.95


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts paired with a confidence score in [0, 1]."""

    if not message or not message.strip():
        return {}

    scored: dict[str, tuple[str, float]] = {}

    def _record(key: str, value: str, conf: float, merge_list: bool = False) -> None:
        if key in scored:
            prev_val, prev_conf = scored[key]
            if merge_list:
                scored[key] = (_merge_list_field(prev_val, value), max(prev_conf, conf))
            elif conf >= prev_conf:
                scored[key] = (value, conf)
        else:
            scored[key] = (value, conf)

    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue
        conf = _sentence_confidence(sentence)

        name = _extract_name(sentence)
        if name:
            _record("name", name, conf)

        location = _extract_location(sentence)
        if location:
            _record("location", location, conf)

        profession = _extract_profession(sentence)
        if profession:
            _record("profession", profession, conf)

        style = _extract_response_style(sentence)
        if style:
            _record("response_style", style, conf, merge_list=True)

        interests = _extract_interests(sentence)
        if interests:
            _record("interests", interests, conf, merge_list=True)

        drink = _extract_favorite_drink(sentence)
        if drink:
            _record("favorite_drink", drink, conf)

        food = _extract_favorite_food(sentence)
        if food:
            _record("favorite_food", food, conf)

        pet = _extract_pet(sentence)
        if pet:
            _record("pet", pet, conf)

    return scored


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    scored = extract_profile_updates_with_confidence(message)
    return {key: value for key, (value, conf) in scored.items() if conf >= min_confidence}


def _shorten(text: str, max_chars: int = 96) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    if not messages or max_items <= 0:
        return ""

    fact_map: dict[str, str] = {}
    topic_lines: list[str] = []
    seen_topics: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "user":
            facts = extract_profile_updates(content)
            for key, value in facts.items():
                label = PROFILE_FIELDS.get(key, key)
                fact_map[label] = value

        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        snippet = f"- {role}: {_shorten(first_sentence, 90)}"
        folded = _norm_fold(snippet)
        if folded not in seen_topics:
            seen_topics.add(folded)
            topic_lines.append(snippet)

    fact_lines = [f"[Fact] {label}: {val}" for label, val in fact_map.items()]
    remaining_slots = max(0, max_items - len(fact_lines))
    selected_topics = topic_lines[-remaining_slots:] if remaining_slots > 0 else []
    combined = fact_lines[:max_items] + selected_topics
    return "\n".join(combined)


def _merge_summaries(existing_summary: str, older_messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Merge previous summary with newly compacted messages, preserving earlier facts."""

    fact_map: dict[str, str] = {}
    topic_lines: list[str] = []
    seen_topics: set[str] = set()

    # 1. Inherit facts and recent topic bullets from existing summary
    for line in (existing_summary or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        fact_match = re.match(r"^\[Fact\]\s*(.+?):\s*(.+)$", cleaned)
        if fact_match:
            fact_map[fact_match.group(1).strip()] = fact_match.group(2).strip()
        else:
            folded = _norm_fold(cleaned)
            if folded not in seen_topics:
                seen_topics.add(folded)
                topic_lines.append(cleaned)

    # 2. Extract new summary from older_messages and merge
    new_summary = summarize_messages(older_messages, max_items=max_items)
    for line in new_summary.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        fact_match = re.match(r"^\[Fact\]\s*(.+?):\s*(.+)$", cleaned)
        if fact_match:
            fact_map[fact_match.group(1).strip()] = fact_match.group(2).strip()
        else:
            folded = _norm_fold(cleaned)
            if folded not in seen_topics:
                seen_topics.add(folded)
                topic_lines.append(cleaned)

    fact_lines = [f"[Fact] {label}: {val}" for label, val in fact_map.items()]
    remaining_slots = max(1, max_items - len(fact_lines)) if len(fact_lines) < max_items else 0
    selected_topics = topic_lines[-remaining_slots:] if remaining_slots > 0 else []
    return "\n".join(fact_lines[:max_items] + selected_topics)


@dataclass
class CompactMemoryManager:
    """Per-thread compact memory manager for long conversations."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(thread_state) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []
            if older:
                existing_summary = str(thread_state["summary"])
                thread_state["summary"] = _merge_summaries(existing_summary, older, max_items=6)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
