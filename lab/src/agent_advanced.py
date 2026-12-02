from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model
from vi_text import normalize_text

_PROFILE_KEYS_BY_LABEL = {label: key for key, label in PROFILE_FIELDS.items()}


def _parse_profile_facts(profile_text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in profile_text.splitlines():
        label, separator, value = line.strip().removeprefix("- ").partition(":")
        key = _PROFILE_KEYS_BY_LABEL.get(label.strip()) if separator else None
        if key and value.strip():
            facts[key] = normalize_text(value)
    return facts


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        if not 0.0 <= self.config.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_scopes: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(memory_thread_id)
            for memory_thread_id in self.thread_scopes.get(thread_id, ())
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        updates = {
            key: value
            for key, (value, confidence) in extract_profile_updates_with_confidence(message).items()
            if confidence >= self.config.confidence_threshold
        }
        self._persist_profile_updates(user_id, updates)

        memory_thread_id = self._memory_thread_id(user_id, thread_id)
        self.thread_scopes.setdefault(thread_id, set()).add(memory_thread_id)
        self.compact_memory.append(memory_thread_id, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(memory_thread_id, "assistant", response)

        self.thread_tokens[thread_id] = (
            self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(self._memory_thread_id(user_id, thread_id))
        prompt_parts = [profile] if profile else []
        if context["summary"]:
            prompt_parts.append(str(context["summary"]))
        prompt_parts.extend(
            f"{item['role']}: {item['content']}" for item in context["messages"]
        )
        return estimate_tokens("\n".join(prompt_parts))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        query = normalize_text(message).casefold()
        facts = self._read_profile_facts(user_id)
        field_markers = {
            "name": ("tên",),
            "location": (
                "ở đâu", "nơi ở", "sống ở", "đang ở", "đang sống", "còn ở", "nơi mình đang sống"
            ),
            "profession": ("nghề", "công việc", "làm gì"),
            "response_style": ("style", "phong cách", "kiểu trả lời", "trả lời như thế nào"),
            "interests": ("mối quan tâm", "quan tâm chính", "quan tâm nhiều", "thích gì"),
            "favorite_drink": ("đồ uống", "uống gì"),
            "favorite_food": ("món ăn", "ăn gì"),
            "pet": ("thú cưng", "nuôi con gì", "con gì"),
        }
        requested = [
            key
            for key, markers in field_markers.items()
            if any(marker in query for marker in markers)
        ]
        if any(phrase in query for phrase in ("mình là ai", "mô tả mình", "tóm tắt về mình")):
            requested = list(PROFILE_FIELDS)

        is_recall = (
            "?" in message
            or query.startswith("tóm tắt ")
            or any(phrase in query for phrase in ("nhắc lại", "nhớ lại", "mô tả mình"))
        )
        if is_recall and requested:
            return "; ".join(
                f"{PROFILE_FIELDS[key]}: {facts.get(key, 'chưa có trong hồ sơ')}"
                for key in requested
            )

        if any(phrase in query for phrase in ("vừa nói gì", "đã nói gì", "tóm tắt cuộc trò chuyện")):
            context = self.compact_memory.context(self._memory_thread_id(user_id, thread_id))
            if context["summary"]:
                return str(context["summary"])
            previous_messages = [
                item["content"]
                for item in context["messages"]
                if item["role"] == "user" and item["content"] != message
            ]
            if previous_messages:
                return previous_messages[-1]

        if is_recall:
            return "Hồ sơ hiện chưa có thông tin để trả lời câu hỏi này."
        return "Mình đã ghi nhận thông tin trong thread này."

    @staticmethod
    def _memory_thread_id(user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}{thread_id}"

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        return _parse_profile_facts(self.profile_store.read_text(user_id))

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return

        profile_text = self.profile_store.read_text(user_id)
        facts = _parse_profile_facts(profile_text)
        facts.update(updates)
        known_prefixes = tuple(f"- {label}:" for label in PROFILE_FIELDS.values())
        preserved_lines = [
            line for line in profile_text.splitlines()
            if line.strip() and not line.strip().startswith(known_prefixes)
        ]
        preserved_lines.extend(
            f"- {PROFILE_FIELDS[key]}: {facts[key]}"
            for key in PROFILE_FIELDS
            if key in facts
        )
        self.profile_store.write_text(user_id, "\n".join(preserved_lines))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
