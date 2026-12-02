from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config pointing `state_dir` into `tmp_path`."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# Profile\n- location: Hà Nội và Hà Nội\n")
    store.write_text("bob", "# Profile\n- location: Cần Thơ\n")
    assert path == store.path_for("alice")
    assert store.file_size("alice") > 0

    # Replace exactly one occurrence
    assert store.edit_text("alice", "Hà Nội", "Huế") is True
    assert store.read_text("alice") == "# Profile\n- location: Huế và Hà Nội\n"
    assert store.edit_text("alice", "Đà Lạt", "Vinh") is False

    # User isolation
    assert "Cần Thơ" in store.read_text("bob")
    assert "Huế" not in store.read_text("bob")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Quân.")
    for i in range(10):
        manager.append("t1", "user", f"Ngữ cảnh dài kiểm tra compact số {i}: " + ("chi tiết kỹ thuật " * 8))

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert "số 9" in ctx["messages"][-1]["content"]
    assert "Minh Quân" in ctx["summary"]

    # Unrelated thread remains independent
    manager.append("t2", "user", "Xin chào")
    assert manager.compaction_count("t2") == 0
    assert len(manager.context("t2")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls across new threads/instances & corrections while Baseline forgets."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    base.reply("u1", "thread_1", "Mình tên là Hải Đăng. Mình đang sống ở Đà Nẵng.")
    assert "hải đăng" in base.reply("u1", "thread_1", "Mình tên gì?")["response"].casefold()
    assert "hải đăng" not in base.reply("u1", "thread_2", "Mình tên gì?")["response"].casefold()
    assert base.memory_file_size("u1") == 0

    adv.reply("u1", "thread_1", "Mình tên là Hải Đăng. Mình đang sống ở Đà Nẵng.")
    adv.reply("u1", "thread_1", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    adv.reply("u1", "thread_1", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")

    # Recreate instance from same state_dir and query on a fresh thread
    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    ans = adv_restarted.reply("u1", "fresh_thread", "Mình tên gì và hiện tại đang ở đâu?")["response"].casefold()
    assert "hải đăng" in ans
    assert "huế" in ans
    assert "đà nẵng" not in ans
    assert "hà nội" not in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(24):
        msg = f"Lượt {i}: " + ("Phân tích hệ thống memory cho agent với ngữ cảnh dài. " * 6)
        base.reply("long_user", "long_thread", msg)
        adv.reply("long_user", "long_thread", msg)

    assert adv.compaction_count("long_thread") > 0
    assert 0 < adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")
