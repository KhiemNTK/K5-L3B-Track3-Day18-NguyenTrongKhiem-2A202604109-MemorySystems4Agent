from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text
from vi_text import normalize_text

_PROFILE_KEYS_BY_LABEL = {label: key for key, label in PROFILE_FIELDS.items()}
_DECAYED_PROFILE_FIELDS = frozenset({"favorite_drink", "favorite_food"})
_PROFILE_TTL = timedelta(days=30)
_FRESHNESS_PREFIX = "- Fact updated at ("
_LIVE_SYSTEM_INSTRUCTION = (
    "Answer in the user's language. Use profile facts as current only when present. "
    "Treat conversation history as context, and do not invent personal facts."
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
        self.chat_model = (
            self._maybe_build_langchain_agent()
            if self.config.live_mode and not force_offline
            else None
        )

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

        if self.chat_model is not None:
            return self._reply_live(user_id, thread_id, message)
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

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = {
            key: value
            for key, (value, confidence) in extract_profile_updates_with_confidence(message).items()
            if confidence >= self.config.confidence_threshold
        }
        self._persist_profile_updates(user_id, updates)

        memory_thread_id = self._memory_thread_id(user_id, thread_id)
        self.thread_scopes.setdefault(thread_id, set()).add(memory_thread_id)
        previous_context = self.compact_memory.context(memory_thread_id)
        had_thread_state = memory_thread_id in self.compact_memory.state
        self.compact_memory.append(memory_thread_id, "user", message)
        context = self.compact_memory.context(memory_thread_id)
        system_parts = [_LIVE_SYSTEM_INSTRUCTION]
        profile = self._active_profile_text(user_id)
        if profile:
            system_parts.append(f"User profile:\n{profile}")
        if context["summary"]:
            system_parts.append(f"Conversation summary:\n{context['summary']}")
        system_prompt = "\n\n".join(system_parts)
        prompt_messages = [{"role": "system", "content": system_prompt}]
        prompt_messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in context["messages"]
            if item["role"] in {"user", "assistant"}
        )
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id) + estimate_tokens(
            _LIVE_SYSTEM_INSTRUCTION
        )

        started_at = perf_counter()
        try:
            result = self.chat_model.invoke(prompt_messages)
        except Exception:
            if had_thread_state:
                self.compact_memory.state[memory_thread_id] = previous_context
            else:
                self.compact_memory.state.pop(memory_thread_id, None)
            raise
        latency_seconds = perf_counter() - started_at
        response = message_text(result).strip()
        if not response:
            if had_thread_state:
                self.compact_memory.state[memory_thread_id] = previous_context
            else:
                self.compact_memory.state.pop(memory_thread_id, None)
            raise RuntimeError("Live provider returned an empty response")

        usage = getattr(result, "usage_metadata", None) or {}
        provider_input_tokens = input_tokens_from_usage([result])
        provider_output_tokens = usage.get("output_tokens")
        if provider_output_tokens is not None:
            provider_output_tokens = int(provider_output_tokens)

        self.compact_memory.append(memory_thread_id, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        provider_total_tokens = (
            provider_input_tokens + provider_output_tokens
            if provider_input_tokens is not None and provider_output_tokens is not None
            else None
        )
        return {
            "response": response,
            "mode": "live",
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_input_tokens,
            "provider_output_tokens": provider_output_tokens,
            "provider_total_tokens": provider_total_tokens,
            "latency_seconds": latency_seconds,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        context = self.compact_memory.context(self._memory_thread_id(user_id, thread_id))
        profile = self._active_profile_text(user_id)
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
        profile_text = self.profile_store.read_text(user_id)
        facts = _parse_profile_facts(profile_text)
        freshness = self._parse_profile_freshness(profile_text)

        legacy_fields = _DECAYED_PROFILE_FIELDS.intersection(facts).difference(freshness)
        if legacy_fields:
            now = utc_now()
            freshness.update({key: now for key in legacy_fields})
            self._write_profile(user_id, profile_text, facts, freshness)

        now = utc_now()
        expired_fields = []
        for key in _DECAYED_PROFILE_FIELDS.intersection(facts):
            updated_at = freshness.get(key)
            if updated_at is not None and now - updated_at >= _PROFILE_TTL:
                del facts[key]
                freshness.pop(key, None)
                expired_fields.append(key)
        if expired_fields:
            self._write_profile(user_id, profile_text, facts, freshness)
        return facts

    def _active_profile_text(self, user_id: str) -> str:
        self._read_profile_facts(user_id)
        return "\n".join(
            line
            for line in self.profile_store.read_text(user_id).splitlines()
            if not line.startswith(_FRESHNESS_PREFIX)
        )

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return

        profile_text = self.profile_store.read_text(user_id)
        facts = _parse_profile_facts(profile_text)
        facts.update(updates)
        freshness = self._parse_profile_freshness(profile_text)
        now = utc_now()
        for key in _DECAYED_PROFILE_FIELDS.intersection(updates):
            freshness[key] = now

        self._write_profile(user_id, profile_text, facts, freshness)

    @staticmethod
    def _parse_profile_freshness(profile_text: str) -> dict[str, datetime]:
        freshness: dict[str, datetime] = {}
        for line in profile_text.splitlines():
            if not line.startswith(_FRESHNESS_PREFIX):
                continue
            field, separator, value = line[len(_FRESHNESS_PREFIX):].partition("): ")
            if field not in _DECAYED_PROFILE_FIELDS or not separator:
                continue
            try:
                timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            if timestamp.tzinfo is not None:
                freshness[field] = timestamp
        return freshness

    def _write_profile(
        self,
        user_id: str,
        profile_text: str,
        facts: dict[str, str],
        freshness: dict[str, datetime],
    ) -> None:
        known_prefixes = tuple(f"- {label}:" for label in PROFILE_FIELDS.values())
        preserved_lines = [
            line for line in profile_text.splitlines()
            if line.strip()
            and not line.strip().startswith(known_prefixes)
            and not line.startswith(_FRESHNESS_PREFIX)
        ]
        preserved_lines.extend(
            f"- {PROFILE_FIELDS[key]}: {facts[key]}"
            for key in PROFILE_FIELDS
            if key in facts
        )
        preserved_lines.extend(
            f"{_FRESHNESS_PREFIX}{key}): {freshness[key].astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')}"
            for key in sorted(_DECAYED_PROFILE_FIELDS)
            if key in facts and key in freshness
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

        return build_chat_model(self.config.model)
