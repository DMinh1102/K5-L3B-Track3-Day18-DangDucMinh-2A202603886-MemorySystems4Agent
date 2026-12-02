from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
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

_UNSAFE_USER_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_QUESTION_ENDINGS = re.compile(
    r"(?:\?|phải không|đúng không|không ạ|như thế nào|ở đâu|làm nghề gì|tên gì|món gì|con gì|là gì)\s*\.?$",
    re.IGNORECASE,
)

_RECALL_REQUEST_MARKERS = (
    "nhắc lại",
    "hãy nhắc",
    "thử nhớ lại",
    "nhớ lại xem",
    "tóm tắt ngắn",
    "mô tả ngắn",
    "cho biết",
    "đâu mới là",
    "có biết",
)

_NAME_PATTERNS = (
    re.compile(
        r"(?:mình\s+tên(?:\s+mình)?|tên\s+mình)\s+(?:là|:)\s*([A-ZÀ-Ỹa-zà-ỹ0-9_]+(?:\s+[A-ZÀ-Ỹa-zà-ỹ0-9_]+){0,3})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:nhắc lại[^:]*:\s*|thứ\s+\w+,\s*)?tên\s+([A-ZÀ-Ỹ][A-ZÀ-Ỹa-zà-ỹ0-9_]*(?:\s+[A-ZÀ-Ỹ][A-ZÀ-Ỹa-zà-ỹ0-9_]*){0,2})(?=[,.;!?]|$)",
    ),
)

_PROFESSION_PATTERNS = (
    re.compile(
        r"(?:mình\s+(?:vẫn\s+)?(?:đang\s+)?làm|làm\s+nghề|nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là|chuyển\s+sang(?:\s+làm)?)\s+"
        r"([A-Za-zÀ-ỹ0-9_+#.-]+(?:\s+[A-Za-zÀ-ỹ0-9_+#.-]+){0,4})",
        re.IGNORECASE,
    ),
)

_STYLE_MARKERS = ("trả lời", "style", "giải thích", "trình bày", "bullet")

_NEGATED_LOC_BEFORE = (
    "không còn ở",
    "không sống ở",
    "không ở",
    "chứ không",
    "ví dụ cũ",
    "trước đó có nhắc",
    "lúc đầu mình nói",
)
_NOISE_LOC_AFTER = (
    "chỉ là nơi đi họp",
    "chỉ là nơi",
    "đi họp",
    "công tác",
    "bay ra họp",
)
_POSITIVE_LOC_BEFORE = (
    "đang sống ở",
    "sống ở",
    "chuyển sang sống ở",
    "chuyển sang ở",
    "đang ở",
    "hiện ở",
    "mình ở",
    "làm việc ở",
    "nơi ở hiện tại là",
    "vẫn ở",
    "sang",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _sanitize_user_id(user_id: str) -> str:
    """Validate and map user_id to a safe, collision-free directory name."""

    raw = (user_id or "").strip()
    if not raw:
        raise ValueError("user_id must not be empty")
    if ".." in raw or "/" in raw or "\\" in raw or ":" in raw:
        raise ValueError(f"Unsafe user_id: {user_id!r}")

    slug = _UNSAFE_USER_ID_CHARS.sub("_", raw).strip("_")
    if not slug:
        slug = "user"
    if slug != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        return f"{slug}_{digest}"
    return slug


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_id = _sanitize_user_id(user_id)
        root = self.root_dir.resolve()
        target = (root / safe_id / "User.md").resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Profile path escapes root_dir: {user_id!r}")
        return target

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
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- key: value` facts from `User.md`."""

        content = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and ":" in stripped:
                key, val = stripped[2:].split(":", 1)
                k = key.strip()
                v = val.strip()
                if k in PROFILE_FIELDS and v:
                    facts[k] = v
        return facts

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("memory_meta.json")

    def _read_meta(self, user_id: str) -> dict[str, dict[str, int]]:
        path = self._meta_path_for(user_id)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_meta(self, user_id: str, meta: dict[str, dict[str, int]]) -> None:
        path = self._meta_path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_facts_dict(self, user_id: str, facts: dict[str, str]) -> Path:
        lines = [f"# User Profile: {user_id}", ""]
        for key in PROFILE_FIELDS:
            if key in facts:
                lines.append(f"- {key}: {facts[key]}")
        for key, value in facts.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- {key}: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")

    def upsert_facts(self, user_id: str, updates: dict[str, str], turn_index: int | None = None) -> Path:
        """Merge extracted updates into `User.md` and persist to disk."""

        existing = self.read_facts(user_id)
        merged = dict(existing)
        meta = self._read_meta(user_id) if turn_index is not None else {}

        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key in {"interests", "response_style"} and key in merged:
                existing_parts = [p.strip() for p in re.split(r"[,;]+", merged[key]) if p.strip()]
                new_parts = [p.strip() for p in re.split(r"[,;]+", clean_val) if p.strip()]
                seen = {p.casefold() for p in existing_parts}
                for part in new_parts:
                    if part.casefold() not in seen:
                        existing_parts.append(part)
                        seen.add(part.casefold())
                merged[key] = ", ".join(existing_parts[:8])
            else:
                merged[key] = clean_val

            if turn_index is not None:
                prev = meta.get(key, {})
                meta[key] = {
                    "last_turn": turn_index,
                    "access_count": int(prev.get("access_count", 0)) + 1,
                }

        if turn_index is not None:
            self._write_meta(user_id, meta)
        return self._write_facts_dict(user_id, merged)

    def touch_facts(self, user_id: str, keys: list[str], turn_index: int) -> None:
        """Reinforce accessed facts so frequently used memories resist decay."""

        if not keys:
            return
        meta = self._read_meta(user_id)
        changed = False
        for key in keys:
            if key in meta:
                meta[key]["last_turn"] = turn_index
                meta[key]["access_count"] = int(meta[key].get("access_count", 0)) + 1
                changed = True
        if changed:
            self._write_meta(user_id, meta)

    def prune_decayed_facts(self, user_id: str, current_turn: int, ttl_turns: int) -> list[str]:
        """Remove facts whose age exceeds `ttl_turns + min(access_count - 1, 3) * 2`."""

        facts = self.read_facts(user_id)
        meta = self._read_meta(user_id)
        if not facts or not meta:
            return []

        removed: list[str] = []
        kept: dict[str, str] = {}
        for key, value in facts.items():
            entry = meta.get(key)
            if entry is None:
                kept[key] = value
                continue
            last_turn = int(entry.get("last_turn", current_turn))
            access_count = int(entry.get("access_count", 1))
            effective_ttl = ttl_turns + min(max(0, access_count - 1), 3) * 2
            if current_turn - last_turn > effective_ttl:
                removed.append(key)
                meta.pop(key, None)
            else:
                kept[key] = value

        if removed:
            self._write_meta(user_id, meta)
            self._write_facts_dict(user_id, kept)
        return removed


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if _QUESTION_ENDINGS.search(s):
        return True
    lower = s.casefold()
    if lower.startswith(("bạn có biết", "có phải", "mình có ", "liệu ")):
        return True
    if any(marker in lower for marker in _RECALL_REQUEST_MARKERS):
        return True
    return False


def _trim_clause_tail(value: str, stop_words: tuple[str, ...]) -> str:
    trimmed = re.split(r"[,.;!?]", value, maxsplit=1)[0].strip()
    lower = trimmed.casefold()
    cut_idx = len(trimmed)
    for word in stop_words:
        m = re.search(rf"\b{re.escape(word)}\b", lower)
        if m and m.start() < cut_idx:
            cut_idx = m.start()
    return trimmed[:cut_idx].strip(" :,-")


def _extract_name(sentence: str) -> str | None:
    lower = sentence.casefold()
    if any(w in lower for w in ("không còn", "đừng ", "ví dụ", "corgi", "chó", "mèo", "thú cưng")):
        return None
    for pat in _NAME_PATTERNS:
        m = pat.search(sentence)
        if m:
            candidate = _trim_clause_tail(
                m.group(1),
                ("và", "hiện", "đang", "ở", "làm", "nghề", "vì", "thích", "nhé"),
            )
            if candidate and len(candidate) >= 2:
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    locations = find_known_locations(sentence)
    if not locations:
        return None

    lower = sentence.casefold()
    chosen: str | None = None
    for loc, pos in locations:
        clause_start = max(lower.rfind(",", 0, pos), lower.rfind(";", 0, pos), 0)
        clause_end_candidates = [idx for idx in (lower.find(",", pos), lower.find(";", pos)) if idx != -1]
        clause_end = min(clause_end_candidates) if clause_end_candidates else len(lower)

        before = lower[clause_start:pos]
        after = lower[pos + len(loc) : clause_end]

        if any(marker in before for marker in _NEGATED_LOC_BEFORE):
            continue
        if any(marker in after for marker in _NOISE_LOC_AFTER):
            continue
        if re.search(r"\btừ\s*$", before.strip()):
            continue

        if any(marker in before for marker in _POSITIVE_LOC_BEFORE) or "nơi ở" in before:
            chosen = loc

    return chosen


def _extract_profession(sentence: str) -> str | None:
    lower = sentence.casefold()
    if "câu đùa" in lower and "nghề" not in lower:
        return None

    chosen: str | None = None
    for pat in _PROFESSION_PATTERNS:
        for m in pat.finditer(sentence):
            start = m.start()
            end = m.end()
            clause_start = max(lower.rfind(",", 0, start), lower.rfind(";", 0, start), 0)
            clause_end_candidates = [idx for idx in (lower.find(",", end), lower.find(";", end)) if idx != -1]
            clause_end = min(clause_end_candidates) if clause_end_candidates else len(lower)

            before = lower[clause_start:start]
            after = lower[end:clause_end]

            if any(neg in before for neg in ("không còn", "đừng nói", "hay là", "như là", "thông tin cũ", "nghề cũ")):
                continue
            if any(neg in after for neg in ("chỉ là câu đùa", "nữa")):
                continue

            candidate = _trim_clause_tail(
                m.group(1),
                ("cho", "ở", "tại", "với", "nữa", "nhé", "chứ", "không đổi", "để", "và"),
            )
            if candidate and candidate.casefold() not in {"gì", "đâu", "nào", "việc", "từ xa"}:
                chosen = candidate
    return chosen


def _extract_style(sentence: str) -> str | None:
    lower = sentence.casefold()
    if not any(marker in lower for marker in _STYLE_MARKERS):
        return None
    if any(skip in lower for skip in ("hỏi lại", "nhắc lại", "nhớ luôn")):
        return None
    if not any(kw in lower for kw in ("ngắn", "gọn", "bullet", "ví dụ", "trade-off", "cấu trúc", "rõ ý")):
        return None
    if any(neg in lower for neg in ("không thích", "tránh")):
        parts = [p.strip() for p in sentence.split(",") if p.strip()]
        positive = [p for p in parts if "không thích" not in p.casefold()]
        if positive:
            return ", ".join(positive)
        return None
    m = re.search(r"(?:trả lời|style(?:\s+trả lời)?|giải thích|trình bày)\s+(.+)", sentence, re.IGNORECASE)
    if m:
        val = m.group(1).strip(" .:")
        if len(val) >= 4:
            return val
    return sentence.strip(" .")


def _extract_interests(sentence: str) -> str | None:
    lower = sentence.casefold()
    if any(w in lower for w in ("món ăn", "đồ uống", "uống ", "cà phê", "chạy bộ", "nghe lo-fi")):
        # Handle mixed sentence like "Mình thích Python, AI ứng dụng và cà phê sữa đá."
        pass

    m = re.search(
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|dài hạn:\s*mình thích|mình thích)\s+([^.!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if not m:
        return None
    raw = m.group(1).strip()
    if any(w in raw.casefold() for w in ("kiểu ", "cách ", "trả lời", "giải thích", "tin này", "sự kiện")):
        return None
    # Filter out drink/hobby noise if technical terms are present
    items = [p.strip() for p in re.split(r",|\bvà\b", raw) if p.strip()]
    tech_items = [
        item
        for item in items
        if not any(non_tech in item.casefold() for non_tech in ("cà phê", "trà", "chạy bộ", "lo-fi", "cách "))
    ]
    if tech_items:
        return ", ".join(tech_items)
    return None


_HEDGE_MARKERS = (
    "có lẽ",
    "chắc là",
    "hình như",
    "có thể sẽ",
    "đang cân nhắc",
    "chưa chắc",
    "nghe nói",
    "biết đâu",
    "tạm thời",
    "thử ",
)
_STRONG_MARKERS = (
    "chắc chắn",
    "hiện tại",
    "đính chính",
    "chuyển sang",
    "không còn",
    "nhắc lại lần cuối",
)


def _sentence_confidence(sentence: str) -> float:
    lower = normalize_text(sentence).casefold()
    score = 0.90
    if any(m in lower for m in _STRONG_MARKERS):
        score = 0.95
    if any(m in lower for m in _HEDGE_MARKERS):
        score -= 0.35
    return round(max(0.0, min(1.0, score)), 2)


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with a deterministic confidence score in [0, 1]."""

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        conf = _sentence_confidence(sentence)

        name = _extract_name(sentence)
        if name:
            updates["name"] = (name, conf)

        location = _extract_location(sentence)
        if location:
            updates["location"] = (location, conf)

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = (profession, conf)

        style = _extract_style(sentence)
        if style:
            updates["response_style"] = (style, conf)

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = (interests, conf)

        m_drink = re.search(
            r"(?:đồ uống yêu thích(?:\s+của\s+mình)?\s+là|vẫn uống)\s+([^.,;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if m_drink:
            drink = _trim_clause_tail(m_drink.group(1), ("như cũ", "nhưng", "và", "để"))
            if drink:
                updates["favorite_drink"] = (drink, conf)

        m_food = re.search(
            r"(?:món ăn yêu thích(?:\s+của\s+mình)?\s+là)\s+([^.,;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if m_food:
            food = m_food.group(1).strip(" .")
            if food:
                updates["favorite_food"] = (food, conf)

        m_pet = re.search(
            r"(?:mình\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.,;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if m_pet:
            pet = _trim_clause_tail(m_pet.group(1), ("vì", "nên", "mà"))
            if pet:
                updates["pet"] = (pet, conf)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from raw user text, filtering questions and noise."""

    return {k: val for k, (val, _conf) in extract_profile_updates_with_confidence(message).items()}


def _truncate_snippet(text: str, max_chars: int = 100) -> str:
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, preserving stable facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    snippets: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if msg.get("role") == "user":
            facts.update(extract_profile_updates(content))
        snippet = _truncate_snippet(content, max_chars=90)
        if snippet:
            snippets.append(f"{msg.get('role', 'user')}: {snippet}")

    parts: list[str] = []
    if facts:
        fact_str = "; ".join(f"{k}={v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_str}")
    if snippets:
        kept = snippets[-max_items:]
        parts.append("History: " + " | ".join(kept))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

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

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary: str = thread["summary"]  # type: ignore[assignment]
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)
        if total_tokens <= self.threshold_tokens:
            return

        if self.keep_messages <= 0:
            to_compact = list(messages)
            recent: list[dict[str, str]] = []
        elif len(messages) > self.keep_messages:
            to_compact = messages[: -self.keep_messages]
            recent = messages[-self.keep_messages :]
        else:
            return

        if not to_compact:
            return

        # Merge previous summary facts with newly compacted messages
        merged_facts: dict[str, str] = {}
        prev_history_items: list[str] = []
        for line in summary.splitlines():
            if line.startswith("Facts: "):
                for item in line[7:].split("; "):
                    if "=" in item:
                        k, v = item.split("=", 1)
                        merged_facts[k.strip()] = v.strip()
            elif line.startswith("History: "):
                prev_history_items = [x.strip() for x in line[9:].split(" | ") if x.strip()]

        for msg in to_compact:
            if msg.get("role") == "user":
                merged_facts.update(extract_profile_updates(msg.get("content", "")))
            snippet = _truncate_snippet(msg.get("content", ""), max_chars=90)
            if snippet:
                prev_history_items.append(f"{msg.get('role', 'user')}: {snippet}")

        summary_lines: list[str] = []
        if merged_facts:
            summary_lines.append("Facts: " + "; ".join(f"{k}={v}" for k, v in merged_facts.items()))
        if prev_history_items:
            summary_lines.append("History: " + " | ".join(prev_history_items[-4:]))

        thread["messages"] = recent
        thread["summary"] = "\n".join(summary_lines)
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


def answer_from_facts(question: str, facts: dict[str, str], raw_profile: str = "") -> str:
    """Generate a deterministic offline reply from known profile facts."""

    q_norm = normalize_text(question)
    q_lower = q_norm.casefold()

    is_recall = _is_question(q_norm) or any(
        kw in q_lower
        for kw in (
            *_RECALL_REQUEST_MARKERS,
            "tóm tắt",
            "nhớ lại",
            "tên gì",
            "ở đâu",
            "nghề gì",
        )
    )
    if not is_recall:
        return "Đã ghi nhận thông tin."

    parts: list[str] = []
    if any(kw in q_lower for kw in ("tên", "là ai")) and "name" in facts:
        parts.append(f"Tên: {facts['name']}")
    if any(kw in q_lower for kw in ("ở đâu", "nơi ở", "sống ở", "còn ở", "đang sống", "nơi mình")) and "location" in facts:
        parts.append(f"Nơi ở hiện tại: {facts['location']}")
    if any(kw in q_lower for kw in ("nghề", "làm gì", "công việc")) and "profession" in facts:
        parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
    if any(kw in q_lower for kw in ("style", "kiểu trả lời", "cách trả lời")) and "response_style" in facts:
        parts.append(f"Style trả lời: {facts['response_style']}")
    if any(kw in q_lower for kw in ("quan tâm", "kỹ thuật")) and "interests" in facts:
        parts.append(f"Mối quan tâm: {facts['interests']}")
    if any(kw in q_lower for kw in ("đồ uống", "uống")) and "favorite_drink" in facts:
        parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
    if any(kw in q_lower for kw in ("món ăn", "món ruột")) and "favorite_food" in facts:
        parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
    if any(kw in q_lower for kw in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
        parts.append(f"Thú cưng: {facts['pet']}")

    if not parts and "là ai" in q_lower:
        for key in ("name", "profession", "location", "interests"):
            if key in facts:
                parts.append(f"{PROFILE_FIELDS[key]}: {facts[key]}")

    if not parts and raw_profile.strip() and not facts:
        return _truncate_snippet(raw_profile, max_chars=240)

    if not parts:
        return "Mình chưa có thông tin đó."

    return "; ".join(parts) + "."
