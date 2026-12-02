from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent_advanced
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


pytestmark = pytest.mark.cp5


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # Hint:
    # - point `state_dir` into tmp_path
    # - reduce compact threshold so compaction happens quickly in tests
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "agent-state",
        compact_threshold_tokens=100,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """TODO CP5: verify `User.md` can be created, updated, and edited."""

    root = tmp_path / "profiles"
    store = UserProfileStore(root)
    user_id = "../ngoc"
    assert store.read_text(user_id) == ""

    path = store.write_text(user_id, "Đà Lạt và Đà Lạt")
    store.write_text("ngoc", "Bắc Ninh")
    assert path.is_file() and path.name == "User.md"
    assert path.resolve().is_relative_to(root.resolve())
    assert path != store.path_for("ngoc")
    assert store.edit_text(user_id, "Đà Lạt", "Vũng Tàu") is True
    assert store.edit_text(user_id, "không có", "x") is False

    reopened = UserProfileStore(root)
    assert reopened.read_text(user_id) == "Vũng Tàu và Đà Lạt"
    assert reopened.read_text("ngoc") == "Bắc Ninh"
    assert reopened.file_size(user_id) == len("Vũng Tàu và Đà Lạt".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """TODO CP5: verify long threads trigger compaction."""

    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    memory.append("notes", "user", "Mình tên là Phương Linh.")
    memory.append("other", "user", "Ghi chú riêng.")
    assert memory.compaction_count("notes") == 0

    recent = []
    for index in range(8):
        message = {"role": "user", "content": f"Ghi chú {index}. " + "Đo độ trễ khi hàng đợi đầy. " * 16}
        memory.append("notes", message["role"], message["content"])
        recent.append(message)

    context = memory.context("notes")
    assert context["compactions"] >= 2
    assert context["compactions"] == memory.compaction_count("notes")
    assert context["messages"] == recent[-2:]
    assert "Phương Linh" in context["summary"]
    assert estimate_tokens(context["summary"]) < estimate_tokens(
        "\n".join(message["content"] for message in recent[:-2])
    )
    assert memory.context("other") == {
        "messages": [{"role": "user", "content": "Ghi chú riêng."}],
        "summary": "",
        "compactions": 0,
    }


def test_cross_session_recall(tmp_path: Path) -> None:
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    name = "Phương Linh"
    question = "Mình tên gì?"

    baseline.reply("owner", "learn", f"Mình tên là {name}.")
    assert name in baseline.reply("owner", "learn", question)["response"]
    assert name not in baseline.reply("owner", "fresh", question)["response"]
    assert name not in baseline.reply("guest", "learn", question)["response"]
    baseline.reply("guest", "learn", "Mình tên là Gia Hân.")
    assert name in baseline.reply("owner", "learn", question)["response"]
    assert not list(config.state_dir.rglob("User.md"))

    advanced.reply("owner", "learn", f"Mình tên là {name}.")
    restarted = AdvancedAgent(config, force_offline=True)
    assert name in restarted.reply("owner", "fresh", question)["response"]
    assert name not in restarted.reply("guest", "fresh", question)["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(20):
        message = f"Log thử tải {index}. " + "Hàng đợi giữ các yêu cầu chưa xử lý. " * 16
        baseline.reply("reader", "experiment", message)
        advanced.reply("reader", "experiment", message)

    assert baseline.compaction_count("experiment") == 0
    assert advanced.compaction_count("experiment") > 0
    assert 0 < advanced.prompt_token_usage("experiment") < baseline.prompt_token_usage("experiment")

    summary = advanced.reply("reader", "experiment", "Tóm tắt cuộc trò chuyện.")["response"]
    assert "Hàng đợi" in summary


def test_profile_correction_ignores_questions_and_future_jobs(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("owner", "learn", "Mình ở Quy Nhơn. Mình làm data analyst. Đồ uống yêu thích là trà sen.")
    agent.reply("owner", "learn", "Giờ mình đang sống ở Hải Phòng. Mình chuyển sang làm data engineer.")
    agent.reply("owner", "learn", "Vinh chỉ là nơi mình đi họp. Mình sẽ làm product manager vào năm sau.")
    agent.reply("owner", "learn", "Mình dự định ở Đà Lạt năm sau.")
    agent.reply("owner", "learn", "Mình không làm sales manager.")
    agent.reply("owner", "ask", "Nhắc lại đồ uống yêu thích của mình là gì.")

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("owner", "fresh", "Hiện tại mình ở đâu, làm nghề gì và thích đồ uống nào?")["response"]
    profile = restarted.profile_store.read_text("owner")
    for text in (answer, profile):
        for value in ("Hải Phòng", "data engineer", "trà sen"):
            assert value in text
        for value in ("Quy Nhơn", "data analyst", "Vinh", "product manager", "Đà Lạt", "sales manager"):
            assert value not in text


def test_confidence_threshold_keeps_uncertain_fact_from_overwriting_confirmed_fact(tmp_path: Path) -> None:
    cautious_config = replace(make_config(tmp_path / "cautious"), confidence_threshold=0.7)
    permissive_config = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.4)
    cautious = AdvancedAgent(cautious_config, force_offline=True)
    permissive = AdvancedAgent(permissive_config, force_offline=True)

    for agent in (cautious, permissive):
        agent.reply("user", "learn", "Đồ uống yêu thích là trà sen.")
        agent.reply("user", "learn", "Hình như đồ uống yêu thích là cà phê.")

    cautious_fact = cautious._read_profile_facts("user")["favorite_drink"]
    permissive_fact = permissive._read_profile_facts("user")["favorite_drink"]
    assert cautious_fact == "trà sen"
    assert permissive_fact == "cà phê"
    cautious_after_restart = AdvancedAgent(cautious_config)
    permissive_after_restart = AdvancedAgent(permissive_config)
    assert "trà sen" in cautious_after_restart.reply("user", "recall", "Đồ uống yêu thích là gì?")["response"]
    assert "cà phê" in permissive_after_restart.reply("user", "recall", "Đồ uống yêu thích là gì?")["response"]


def test_volatile_preferences_expire_and_reconfirmation_refreshes_ttl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(agent_advanced, "utc_now", lambda: now)
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("user", "learn", "Đồ uống yêu thích là trà sen. Món ăn yêu thích là mì Quảng.")
    profile_path = agent.profile_store.path_for("user")
    assert "2026-01-01T00:00:00Z" in profile_path.read_text(encoding="utf-8")

    now += timedelta(days=29)
    before_expiry = AdvancedAgent(config, force_offline=True)
    answer = before_expiry.reply("user", "recall", "Nhắc lại đồ uống và món ăn yêu thích.")["response"]
    assert "trà sen" in answer and "mì Quảng" in answer

    now += timedelta(days=1)
    at_expiry = AdvancedAgent(config, force_offline=True)
    expired = at_expiry.reply("user", "recall", "Đồ uống và món ăn yêu thích là gì?")["response"]
    assert "trà sen" not in expired and "mì Quảng" not in expired
    assert "chưa có trong hồ sơ" in expired
    stored_after_expiry = at_expiry.profile_store.read_text("user")
    assert "trà sen" not in stored_after_expiry and "mì Quảng" not in stored_after_expiry

    now += timedelta(days=1)
    reconfirmed = AdvancedAgent(config, force_offline=True)
    reconfirmed.reply("user", "learn", "Đồ uống yêu thích là cà phê.")
    now += timedelta(days=29)
    still_fresh = AdvancedAgent(config, force_offline=True)
    answer = still_fresh.reply("user", "recall", "Đồ uống yêu thích là gì?")["response"]
    assert "cà phê" in answer

    now += timedelta(days=1)
    expired_again = AdvancedAgent(config, force_offline=True)
    answer = expired_again.reply("user", "recall", "Đồ uống yêu thích là gì?")["response"]
    assert "cà phê" not in answer

    legacy = AdvancedAgent(config, force_offline=True)
    legacy.profile_store.write_text("legacy", "- Đồ uống yêu thích: cacao\n")
    assert "cacao" in legacy.reply("legacy", "recall", "Đồ uống yêu thích là gì?")["response"]
    assert "2026-03-03T00:00:00Z" in legacy.profile_store.read_text("legacy")
    now += timedelta(days=30)
    legacy_after_expiry = AdvancedAgent(config, force_offline=True)
    assert "cacao" not in legacy_after_expiry.reply(
        "legacy", "recall", "Đồ uống yêu thích là gì?"
    )["response"]


def test_live_mode_routes_through_provider_and_reports_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(make_config(tmp_path), live_mode=True)

    class FakeChatModel:
        def __init__(self) -> None:
            self.messages = []

        def invoke(self, messages):
            self.messages = messages
            return SimpleNamespace(
                content="Tên bạn là Lan Anh.",
                usage_metadata={"input_tokens": 13, "output_tokens": 5},
            )

    fake_model = FakeChatModel()
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda provider: fake_model)
    agent = AdvancedAgent(config, force_offline=False)
    answer = agent.reply("user", "live-thread", "Mình tên là Lan Anh. Mình tên gì?")

    assert answer["mode"] == "live"
    assert answer["response"] == "Tên bạn là Lan Anh."
    assert answer["provider_input_tokens"] == 13
    assert answer["provider_output_tokens"] == 5
    assert answer["provider_total_tokens"] == 18
    assert answer["latency_seconds"] >= 0
    assert "Tên: Lan Anh" in fake_model.messages[0]["content"]
    assert fake_model.messages[-1] == {"role": "user", "content": "Mình tên là Lan Anh. Mình tên gì?"}
    expected_tokens = estimate_tokens("Mình tên là Lan Anh. Mình tên gì?") + estimate_tokens(
        answer["response"]
    )
    assert agent.token_usage("live-thread") == expected_tokens

    offline = AdvancedAgent(replace(config, state_dir=tmp_path / "offline"), force_offline=True)
    offline.reply("user", "offline-thread", "Mình tên là Lan Anh.")
    offline_recall = offline.reply("user", "offline-recall", "Mình tên gì?")
    assert offline_recall["mode"] == "offline"
    assert "Lan Anh" in offline_recall["response"]

    class FailingChatModel:
        def invoke(self, messages):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda provider: FailingChatModel())
    failed = AdvancedAgent(replace(config, state_dir=tmp_path / "failed"), force_offline=False)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        failed.reply("user", "retryable-thread", "Mình tên là Lan Anh.")
    memory_id = failed._memory_thread_id("user", "retryable-thread")
    assert failed.compact_memory.context(memory_id) == {
        "messages": [],
        "summary": "",
        "compactions": 0,
    }
    assert failed.token_usage("retryable-thread") == 0
