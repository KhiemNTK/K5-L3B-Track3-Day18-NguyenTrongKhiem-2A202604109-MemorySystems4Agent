from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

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

_PROFILE_KEYS_BY_LABEL = {label: key for key, label in PROFILE_FIELDS.items()}
_HYPOTHETICAL_PATTERN = re.compile(r"\b(?:sẽ|dự định|dự kiến|định|muốn|tính|nếu)\b", re.IGNORECASE)
_RECALL_PROMPT_PATTERN = re.compile(
    r"\b(?:nhắc lại|nhắc giúp|nhớ lại|thử nhớ lại)\b|^tóm tắt\b|"
    r"\bhãy\s+(?:nhắc|kể lại|liệt kê)\b|"
    r"\b(?:là gì|ở đâu|như thế nào|con gì|uống gì|ăn gì)\b",
    re.IGNORECASE,
)
_ROLE_PATTERN = re.compile(
    r"\b((?:[a-zA-ZÀ-ỹ0-9.+#/-]+\s+){0,2}"
    r"(?:engineer|manager|developer|scientist|analyst|designer|architect|"
    r"teacher|student|doctor|nurse|lawyer|researcher|writer|founder|"
    r"consultant|specialist|kỹ sư|giáo viên))\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    length = len((text or "").strip())
    return (length + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # TODO CP1: slugify or sanitize the user id before building the file path.
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("user_id must be a non-empty string")

        root = Path(self.root_dir).resolve()
        profile_path = root / hashlib.sha256(user_id.encode("utf-8")).hexdigest() / "User.md"
        if not profile_path.resolve().is_relative_to(root):
            raise ValueError("user profile path escapes the profile directory")
        return profile_path

    def read_text(self, user_id: str) -> str:
        # TODO CP1: return file content or an empty default markdown profile.
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        # TODO CP1: write markdown to disk and return the file path.
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # TODO CP1: replace one occurrence inside User.md and return whether it changed.
        if not search_text:
            return False

        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        # TODO CP1: return the current file size in bytes.
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(
        r"\s+(?:chứ|nhưng|tuy nhiên|còn)\s+|[,;]\s*",
        sentence,
        flags=re.IGNORECASE,
    )
    return [part.strip() for part in parts if part.strip()]


def _capture(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    value = normalize_text(match.group(1)).strip(" \t:–—-")
    return value or None


def _location_updates(clause: str) -> str | None:
    locations = find_known_locations(clause)
    if not locations:
        return None

    correction = re.search(
        r"\b(?:nơi ở|chỗ ở)(?: hiện tại)?\b.{0,45}\b(?:cập nhật|đổi|chuyển)\b.{0,45}\bsang\b",
        clause,
        re.IGNORECASE,
    )
    if correction and not _HYPOTHETICAL_PATTERN.search(clause, 0, correction.end()):
        return locations[-1][0]

    for location, position in locations:
        before = clause[:position]
        after = clause[position + len(location):]
        if _HYPOTHETICAL_PATTERN.search(before) or re.search(
            r"\b(?:không còn|không|chưa|đừng|trước đây|lúc đầu|ban đầu)\b",
            before,
            re.IGNORECASE,
        ):
            continue
        if re.search(r"\b(?:chỉ là|đi họp|bay ra|du lịch|ghé thăm|tới thăm|làm việc ở)\b", clause, re.IGNORECASE):
            continue

        residence_prefix = re.search(
            r"(?:\b(?:mình|tôi)\b.{0,35}\b(?:đang\s+)?(?:sống|ở)\s+(?:tại\s+)?|"
            r"\b(?:hiện(?: tại)?|giờ)\s+(?:mình\s+)?(?:đang\s+)?(?:sống|ở)\s+(?:tại\s+)?|"
            r"\b(?:nơi ở|chỗ ở)(?: hiện tại)?\s+(?:là\s+)?|"
            r"\b(?:mình|tôi)\s+chuyển sang\s+(?:sống\s+)?ở\s+)\s*$",
            clause[:position],
            re.IGNORECASE,
        )
        if residence_prefix and not re.match(r"\s*(?:nữa|đâu)", after, re.IGNORECASE):
            return location
    return None


def _profession_update(clause: str) -> str | None:
    if re.search(r"\b(?:không còn|không phải|chỉ là câu đùa|đùa với|hay là chuyển sang)\b", clause, re.IGNORECASE):
        return None

    context_patterns = (
        re.compile(r"\b(?:mình|tôi)\b.{0,80}\b(?:làm|là)\s+", re.IGNORECASE),
        re.compile(
            r"\bnghề(?: nghiệp)?(?: hiện tại)?(?: của mình)?\s+(?:thì\s+)?(?:vẫn\s+)?là\s+",
            re.IGNORECASE,
        ),
        re.compile(r"\bchuyển sang\s+", re.IGNORECASE),
    )
    for pattern in context_patterns:
        for context in pattern.finditer(clause):
            prefix = clause[:context.end()]
            if _HYPOTHETICAL_PATTERN.search(prefix) or re.search(
                r"\b(?:không|chưa|từng|trước đây)\b", prefix, re.IGNORECASE
            ):
                continue
            role = _ROLE_PATTERN.match(clause[context.end():])
            if role:
                return normalize_text(role.group(1))
    return None


# shortcut: recognizes common Vietnamese profile phrasings, expand patterns when new wording needs support.
def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?") or _RECALL_PROMPT_PATTERN.search(sentence):
            continue

        name = _capture(
            r"\b(?:(?:mình|tôi)\s+tên|tên\s+(?:mình|tôi))\s+là\s+([^,.!?;]+)",
            sentence,
        )
        if name:
            updates["name"] = name

        for clause in _split_clauses(sentence):
            location = _location_updates(clause)
            if location:
                updates["location"] = location
            profession = _profession_update(clause)
            if profession:
                updates["profession"] = profession

        drink = _capture(
            r"(?:đồ uống yêu thích(?: của mình)?\s*(?:là|:)\s*)([^.!?;]+)",
            sentence,
        )
        if not drink:
            drink = _capture(r"\b(?:mình|tôi)\s+vẫn uống\s+(.+?)\s+như cũ\b", sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _capture(
            r"(?:món ăn yêu thích(?: của mình)?\s*(?:là|:)\s*)([^.!?;]+)",
            sentence,
        )
        if food:
            updates["favorite_food"] = food

        pet = _capture(
            r"\b(?:mình|tôi)\s+nuôi\s+(?:một\s+)?(?:bé\s+)?([^.!?;]+)",
            sentence,
        )
        if pet:
            updates["pet"] = pet
        elif re.search(r"\bcon\s+[\wÀ-ỹ]+\s+tên\s+", sentence, re.IGNORECASE):
            pet = _capture(r"\bcon\s+([^.!?;]+)", sentence)
            if pet:
                updates["pet"] = pet

        interests = _capture(
            r"\b(?:mình|tôi)\s+(?:đang\s+)?quan tâm(?: nhiều)?\s+đến\s+([^.!?;]+)",
            sentence,
        )
        if interests:
            updates["interests"] = interests

        if re.search(
            r"\b(?:trả lời|style trả lời|câu trả lời)\b.*"
            r"\b(?:muốn|thích|ngắn gọn|bullet|ví dụ|trade-off|rõ ý|có cấu trúc)\b",
            sentence,
            re.IGNORECASE,
        ):
            updates["response_style"] = sentence[:240]

    return updates


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """TODO B1: attach a deterministic, explainable confidence to each extracted fact."""

    uncertain = re.compile(r"\b(?:hình như|có lẽ|chưa chắc|không chắc|không nhớ rõ|nghe nói)\b", re.IGNORECASE)
    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        confidence = 0.45 if uncertain.search(sentence) else 0.95
        for key, value in extract_profile_updates(sentence).items():
            updates[key] = (value, confidence)
    return updates


def _shorten(text: str, limit: int = 180) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit - 40].rstrip()} … {text[-38:].lstrip()}"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    facts: dict[str, str] = {}
    candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    relevance = re.compile(
        r"\b(?:nhớ|muốn|thích|quan tâm|ưu tiên|hiện tại|cập nhật|đính chính|"
        r"bài học|kết luận|quan trọng|trade-off|mục tiêu)\b",
        re.IGNORECASE,
    )

    for index, message in enumerate(messages):
        raw_content = message.get("content", "")
        content = raw_content if message.get("role") == "summary" else normalize_text(raw_content)
        if not content:
            continue

        if message.get("role") == "summary":
            for line in content.splitlines():
                match = re.match(r"-\s*([^:]+):\s*(.+)$", line.strip())
                if match:
                    key = _PROFILE_KEYS_BY_LABEL.get(match.group(1).strip())
                    if key:
                        facts[key] = normalize_text(match.group(2))
        elif message.get("role") == "user":
            facts.update(extract_profile_updates(content))

        for sentence in split_sentences(content):
            if sentence.endswith("?"):
                continue
            normalized = normalize_text(sentence)
            if message.get("role") == "summary" and normalized.startswith("- "):
                label, separator, value = normalized[2:].partition(":")
                if not separator:
                    continue
                if label.strip() in _PROFILE_KEYS_BY_LABEL:
                    continue
                if label.strip() == "Ghi chú":
                    normalized = value.strip()
            identity = normalized.casefold()
            if identity in seen:
                continue
            seen.add(identity)
            score = 2 if relevance.search(normalized) else 1
            if message.get("role") == "summary":
                score += 1
            candidates.append((score, index, _shorten(normalized)))

    selected = sorted(candidates, key=lambda item: (item[0], item[1]), reverse=True)[:max(0, max_items)]
    selected.sort(key=lambda item: item[1])

    lines = [f"- {PROFILE_FIELDS[key]}: {_shorten(value)}" for key, value in facts.items()]
    lines.extend(f"- Ghi chú: {sentence}" for _, _, sentence in selected)
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed
        thread = self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0},
        )
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        summary = thread["summary"]
        assert isinstance(summary, str)
        context_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(f"{message['role']} {message['content']}")
            for message in messages
        )
        keep_count = max(0, self.keep_messages)
        if context_tokens <= self.threshold_tokens or len(messages) <= keep_count:
            return

        split_at = len(messages) - keep_count
        old_messages = messages[:split_at]
        recent_messages = messages[split_at:]
        summary_messages = [{"role": "summary", "content": summary}] if summary else []
        thread["summary"] = summarize_messages([*summary_messages, *old_messages])
        thread["messages"] = recent_messages
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [message.copy() for message in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
