from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent memory + persistent `User.md` + compact memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_ttl_turns: int | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_ttl_turns = decay_ttl_turns
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scoped_keys: dict[str, list[str]] = {}
        self._user_turn_counter: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        keys = self._thread_scoped_keys.setdefault(thread_id, [])
        if scoped not in keys:
            keys.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_scoped_keys.get(thread_id, [])
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        turn_idx = self._user_turn_counter.get(user_id, 0) + 1
        self._user_turn_counter[user_id] = turn_idx

        if self.decay_ttl_turns is not None:
            self.profile_store.prune_decayed_facts(user_id, turn_idx, self.decay_ttl_turns)

        scored = extract_profile_updates_with_confidence(message)
        updates = {
            k: val for k, (val, conf) in scored.items() if conf >= self.config.confidence_threshold
        }
        if updates:
            self.profile_store.upsert_facts(
                user_id,
                updates,
                turn_index=turn_idx if self.decay_ttl_turns is not None else None,
            )

        scoped = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped, "assistant", reply_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        scoped = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m["content"]) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.read_facts(user_id)
        raw_profile = self.profile_store.read_text(user_id)
        reply = answer_from_facts(message, facts, raw_profile=raw_profile)
        if self.decay_ttl_turns is not None and facts:
            reply_lower = reply.casefold()
            used_keys = [k for k, v in facts.items() if v.casefold() in reply_lower]
            if used_keys:
                self.profile_store.touch_facts(user_id, used_keys, self._user_turn_counter.get(user_id, 0))
        return reply

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        turn_idx = self._user_turn_counter.get(user_id, 0) + 1
        self._user_turn_counter[user_id] = turn_idx

        if self.decay_ttl_turns is not None:
            self.profile_store.prune_decayed_facts(user_id, turn_idx, self.decay_ttl_turns)

        scored = extract_profile_updates_with_confidence(message)
        updates = {
            k: val for k, (val, conf) in scored.items() if conf >= self.config.confidence_threshold
        }
        if updates:
            self.profile_store.upsert_facts(
                user_id,
                updates,
                turn_index=turn_idx if self.decay_ttl_turns is not None else None,
            )

        scoped = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped)
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]

        sys_parts = [
            "Bạn là trợ lý AI có bộ nhớ dài hạn. Hãy trả lời ngắn gọn, chính xác bằng tiếng Việt dựa trên hồ sơ người dùng và ngữ cảnh dưới đây.",
        ]
        if profile_text.strip():
            sys_parts.append(f"Hồ sơ người dùng (User.md):\n{profile_text.strip()}")
        if summary_text.strip():
            sys_parts.append(f"Tóm tắt lịch sử trước:\n{summary_text.strip()}")

        payload_messages = [{"role": "system", "content": "\n\n".join(sys_parts)}, *recent_messages]
        result = self.langchain_agent.invoke(
            {"messages": payload_messages},
            config={"configurable": {"thread_id": scoped}},
        )
        msgs = result.get("messages", [])
        reply_text = message_text(msgs[-1]) if msgs else ""
        recent = turn_messages(msgs)
        provider_input = input_tokens_from_usage(recent)
        turn_prompt_tokens = (
            provider_input
            if provider_input is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )

        self.compact_memory.append(scoped, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            checkpointer=InMemorySaver(),
        )
