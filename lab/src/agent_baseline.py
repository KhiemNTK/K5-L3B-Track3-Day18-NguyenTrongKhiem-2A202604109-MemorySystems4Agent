from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        question = normalize_text(message).casefold()
        field_markers = {
            "name": ("tên",),
            "location": ("ở đâu", "nơi ở", "sống ở", "đang ở"),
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
            if any(marker in question for marker in markers)
        ]
        if any(phrase in question for phrase in ("mình là ai", "mô tả mình", "tóm tắt về mình")):
            requested = list(PROFILE_FIELDS)

        is_recall = "?" in message or any(
            phrase in question for phrase in ("nhắc lại", "nhớ lại", "mô tả mình", "tóm tắt về mình")
        )
        if is_recall and requested:
            response = "; ".join(
                f"{PROFILE_FIELDS[key]}: {facts.get(key, 'chưa được nhắc tới trong thread này')}"
                for key in requested
            )
        elif is_recall:
            response = "Trong thread này chưa có đủ thông tin để trả lời câu hỏi đó."
        else:
            response = "Mình đã ghi nhận thông tin trong thread này."

        session.prompt_tokens_processed += estimate_tokens(
            "\n".join(item["content"] for item in session.messages)
        )
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
