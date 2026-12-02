from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import benchmark
from config import load_config
from memory_store import (
    CompactMemoryManager,
    MemoryDecayPolicy,
    UserProfileStore,
    extract_profile_updates_with_confidence,
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("an_nguyen") == ""
    assert store.file_size("an_nguyen") == 0

    written_path = store.write_text("an_nguyen", "# Profile\n- Thành phố: Huế và Huế\n")
    assert written_path.exists()
    assert written_path == store.path_for("an_nguyen")
    assert store.file_size("an_nguyen") > 0

    assert store.edit_text("an_nguyen", "Huế", "Đà Nẵng") is True
    assert store.read_text("an_nguyen") == "# Profile\n- Thành phố: Đà Nẵng và Huế\n"

    assert store.edit_text("an_nguyen", "không có trong file", "X") is False
    assert UserProfileStore(tmp_path / "profiles").read_text("an_nguyen").startswith("# Profile")


def test_compact_trigger(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread_long", "user", "Mình tên là Minh Tâm.")
    for i in range(6):
        manager.append(
            "thread_long",
            "user",
            f"Ghi chú dài về kiến trúc bộ nhớ cho tác tử thông minh đoạn {i}. " * 6,
        )
    manager.append("thread_long", "user", "Tin nhắn gần nhất thứ nhất.")
    manager.append("thread_long", "user", "Tin nhắn gần nhất thứ hai.")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 1
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert "minh tâm" in _fold(str(ctx["summary"]))
    assert [m["content"] for m in ctx["messages"]] == [
        "Tin nhắn gần nhất thứ nhất.",
        "Tin nhắn gần nhất thứ hai.",
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Bảo Trâm. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("baotram", "session_1", intro)
    advanced.reply("baotram", "session_1", intro)

    question = "Mình tên gì, đang ở đâu và làm nghề gì?"
    base_ans = _fold(baseline.reply("baotram", "session_2", question)["response"])
    assert "bảo trâm" not in base_ans
    assert "cần thơ" not in base_ans
    assert baseline.memory_file_size("baotram") == 0

    # Recreate AdvancedAgent from disk to verify persistence is not RAM-only.
    reloaded = AdvancedAgent(cfg, force_offline=True)
    adv_ans = _fold(reloaded.reply("baotram", "session_2", question)["response"])
    assert "bảo trâm" in adv_ans
    assert "cần thơ" in adv_ans
    assert "data engineer" in adv_ans
    assert reloaded.memory_file_size("baotram") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for turn_idx in range(24):
        text = f"Lượt trao đổi kỹ thuật số {turn_idx} về tối ưu ngữ cảnh và bộ nhớ dài hạn. " * 8
        baseline.reply("stress_user", "long_thread", text)
        advanced.reply("stress_user", "long_thread", text)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_out_of_dataset_correction_and_noise(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("khanh_linh", "t1", "Mình tên là Khánh Linh. Mình đang sống ở Cần Thơ và làm data analyst.")
    agent.reply("khanh_linh", "t1", "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Vũng Tàu.")
    agent.reply("khanh_linh", "t1", "Hải Phòng chỉ là nơi mình đi công tác, mình không sống ở đó.")
    agent.reply("khanh_linh", "t1", "Designer chỉ là câu đùa, nghề hiện tại của mình chuyển sang data engineer.")
    agent.reply("khanh_linh", "t2", "Mình có đang sống ở Cần Thơ không?")

    reloaded = AdvancedAgent(cfg, force_offline=True)
    ans = _fold(reloaded.reply("khanh_linh", "t3", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    assert "vũng tàu" in ans
    assert "data engineer" in ans
    assert "cần thơ" not in ans
    assert "hải phòng" not in ans
    assert "data analyst" not in ans
    assert "designer" not in ans


def test_user_isolation_and_unsafe_path_rejected(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_alpha", "t1", "Mình tên là Quốc Anh. Mình đang sống ở Quy Nhơn.")
    agent.reply("u_beta", "t1", "Mình tên là Thu Hà. Mình đang sống ở Đà Lạt.")

    ans_alpha = _fold(agent.reply("u_alpha", "t2", "Mình tên gì và đang ở đâu?")["response"])
    assert "quốc anh" in ans_alpha and "quy nhơn" in ans_alpha
    assert "thu hà" not in ans_alpha and "đà lạt" not in ans_alpha

    with pytest.raises(ValueError):
        agent.profile_store.path_for("../escape")


def test_benchmark_clean_state_repeatability(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    sample = [
        {
            "id": "mini-1",
            "user_id": "tester",
            "turns": [
                "Mình tên là Hoàng Nam.",
                "Mình đang sống ở Nha Trang và thích uống trà đào.",
            ],
            "recall_questions": [
                {
                    "question": "Mình tên gì và đang ở đâu?",
                    "expected_contains": ["Hoàng Nam", "Nha Trang"],
                }
            ],
        }
    ]

    cfg_run1 = replace(cfg, state_dir=tmp_path / "run1")
    cfg_run2 = replace(cfg, state_dir=tmp_path / "run2")
    row1 = benchmark.run_agent_benchmark("Advanced", AdvancedAgent(cfg_run1, force_offline=True), sample, cfg_run1)
    row2 = benchmark.run_agent_benchmark("Advanced", AdvancedAgent(cfg_run2, force_offline=True), sample, cfg_run2)

    assert row1 == row2
    assert row1.recall_score == 1.0
    assert row1.memory_growth_bytes > 0


def test_bonus_b1_confidence_threshold_filters_uncertain_facts(tmp_path: Path) -> None:
    uncertain_msg = "Có thể mình sẽ chuyển sang sống ở Đà Lạt, nhưng chưa chắc."
    direct_msg = "Mình đang sống ở Huế."

    scored_low = extract_profile_updates_with_confidence(uncertain_msg)
    scored_high = extract_profile_updates_with_confidence(direct_msg)
    assert scored_low["location"][1] < 0.7 < scored_high["location"][1]

    # Strict default threshold (0.7) keeps confirmed fact and blocks uncertain guess.
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u1", "t1", direct_msg)
    strict_agent.reply("u1", "t1", uncertain_msg)
    strict_ans = _fold(strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in strict_ans and "đà lạt" not in strict_ans

    # Permissive threshold (0.3) allows the low-confidence guess to overwrite location.
    loose_cfg = replace(make_config(tmp_path / "loose"), confidence_threshold=0.3)
    loose_agent = AdvancedAgent(loose_cfg, force_offline=True)
    loose_agent.reply("u1", "t1", direct_msg)
    loose_agent.reply("u1", "t1", uncertain_msg)
    loose_ans = _fold(loose_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà lạt" in loose_ans


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    policy = MemoryDecayPolicy(half_life_turns=3.0, min_strength=0.35, reinforce_boost=0.8)
    agent = AdvancedAgent(cfg, force_offline=True, decay_policy=policy)

    # Turn 1: store two facts (name + favorite_food)
    agent.reply("u_decay", "t1", "Mình tên là Minh Quân. Món ăn yêu thích là bún bò.")

    # Turns 2..7: keep reinforcing location/name, never re-mention favorite_food
    for i in range(6):
        if i % 2 == 0:
            agent.reply("u_decay", "t1", "Mình tên là Minh Quân, hôm nay vẫn làm dự án.")
        else:
            agent.reply("u_decay", "t1", f"Trao đổi công việc bình thường lượt {i}.")

    facts_after = agent.profile_store.read_facts("u_decay")
    assert "name" in facts_after
    # Unreinforced fact decayed away -> demonstrates both cleanup and risk of forgetting valid facts.
    assert "favorite_food" not in facts_after
    ans = _fold(agent.reply("u_decay", "t2", "Mình tên gì và món ăn yêu thích là gì?")["response"])
    assert "minh quân" in ans
    assert "bún bò" not in ans


def test_bonus_b3_live_mode_routing_and_usage_with_stub_model(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    class _FakeMsg:
        def __init__(self, content: str, usage_metadata: dict | None = None):
            self.content = content
            self.usage_metadata = usage_metadata or {}

    fake_lc = types.ModuleType("langchain_core.messages")
    fake_lc.SystemMessage = _FakeMsg
    fake_lc.HumanMessage = _FakeMsg
    fake_lc.AIMessage = _FakeMsg
    monkeypatch.setitem(sys.modules, "langchain_core.messages", fake_lc)

    class _StubModel:
        def __init__(self):
            self.seen_prompts: list[list[str]] = []

        def invoke(self, messages):
            self.seen_prompts.append([m.content for m in messages])
            joined = " ".join(m.content for m in messages)
            if "Huế" in joined:
                return _FakeMsg("Bạn đang ở Huế.", {"input_tokens": 42})
            return _FakeMsg("Mình chưa có thông tin đó.", {"input_tokens": 18})

    stub = _StubModel()
    cfg = replace(make_config(tmp_path), live_mode=True)
    monkeypatch.setattr("agent_advanced.build_chat_model", lambda _cfg: stub)
    monkeypatch.setattr("agent_baseline.build_chat_model", lambda _cfg: stub)

    base = BaselineAgent(cfg, force_offline=False)
    adv = AdvancedAgent(cfg, force_offline=False)

    base.reply("u_live", "t1", "Mình đang sống ở Huế.")
    adv.reply("u_live", "t1", "Mình đang sống ở Huế.")

    base_res = base.reply("u_live", "t2", "Mình đang ở đâu?")
    adv_res = adv.reply("u_live", "t2", "Mình đang ở đâu?")

    assert base_res["mode"] == "live" and adv_res["mode"] == "live"
    assert "huế" not in _fold(base_res["response"])
    assert "huế" in _fold(adv_res["response"])
    assert adv.prompt_token_usage("t2") == 42
    assert base.prompt_token_usage("t2") == 18
