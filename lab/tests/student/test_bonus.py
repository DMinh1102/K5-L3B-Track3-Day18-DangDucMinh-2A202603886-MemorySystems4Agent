from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_with_confidence


def _bonus_config(tmp_path: Path, confidence_threshold: float = 0.7):
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        confidence_threshold=confidence_threshold,
    )


def test_b1_confidence_threshold_filters_hedged_facts(tmp_path: Path) -> None:
    """B1: Low-confidence hedged statements are blocked at threshold=0.7, allowed at 0.5."""

    hedged_msg = "Có lẽ mình sẽ chuyển sang sống ở Cần Thơ."
    confident_msg = "Mình đang sống ở Huế."

    scored_hedged = extract_profile_updates_with_confidence(hedged_msg)
    scored_confident = extract_profile_updates_with_confidence(confident_msg)
    assert scored_hedged["location"][1] < 0.7
    assert scored_confident["location"][1] >= 0.7

    # High threshold (default 0.7): hedged fact is NOT persisted
    cfg_strict = _bonus_config(tmp_path / "strict", confidence_threshold=0.7)
    strict_agent = AdvancedAgent(cfg_strict, force_offline=True)
    strict_agent.reply("u1", "t1", confident_msg)
    strict_agent.reply("u1", "t1", hedged_msg)
    strict_ans = strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "huế" in strict_ans
    assert "cần thơ" not in strict_ans

    # Low threshold (0.5): same hedged fact IS persisted
    cfg_permissive = _bonus_config(tmp_path / "permissive", confidence_threshold=0.5)
    permissive_agent = AdvancedAgent(cfg_permissive, force_offline=True)
    permissive_agent.reply("u1", "t1", confident_msg)
    permissive_agent.reply("u1", "t1", hedged_msg)
    perm_ans = permissive_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "cần thơ" in perm_ans


def test_b2_controlled_memory_decay_prunes_unreinforced_facts(tmp_path: Path) -> None:
    """B2: Unreinforced facts decay after ttl_turns while frequently recalled facts survive."""

    cfg = _bonus_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True, decay_ttl_turns=3)

    # Turn 1: store two facts (name + favorite_drink)
    agent.reply("u_decay", "t1", "Mình tên là Minh Anh. Đồ uống yêu thích là matcha.")
    size_initial = agent.memory_file_size("u_decay")
    assert size_initial > 0

    # Turn 2 & 3: reinforce `name` via recall, leave `favorite_drink` untouched
    assert "minh anh" in agent.reply("u_decay", "t2", "Mình tên gì?")["response"].casefold()
    agent.reply("u_decay", "t3", "Hôm nay trời khá mát.")
    agent.reply("u_decay", "t4", "Mình đang đọc tài liệu.")
    agent.reply("u_decay", "t5", "Tiếp tục ghi chú công việc.")

    # By turn 5-6: favorite_drink (last_turn=1, access_count=1, effective_ttl=3) has aged > 3 and decays;
    # name (reinforced at turn 2, access_count=2, effective_ttl=5) survives!
    ans = agent.reply("u_decay", "t6", "Mình tên gì và đồ uống yêu thích là gì?")["response"].casefold()
    assert "minh anh" in ans
    assert "matcha" not in ans
    assert agent.memory_file_size("u_decay") < size_initial
