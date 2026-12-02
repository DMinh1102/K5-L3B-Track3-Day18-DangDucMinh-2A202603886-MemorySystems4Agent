from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only (no persistent `User.md`, no compaction)."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        # Extract facts only from messages within this single thread
        thread_facts: dict[str, str] = {}
        for msg in session.messages[:-1]:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))
        thread_facts.update(extract_profile_updates(message))

        reply_text = answer_from_facts(message, thread_facts)
        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        msgs = result.get("messages", [])
        reply_text = message_text(msgs[-1]) if msgs else ""
        recent = turn_messages(msgs)
        provider_input = input_tokens_from_usage(recent)
        turn_prompt_tokens = (
            provider_input
            if provider_input is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )

        session.messages.append({"role": "assistant", "content": reply_text})
        session.prompt_tokens_processed += turn_prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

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
            system_prompt="Bạn là trợ lý AI hữu ích. Chỉ dựa vào hội thoại trong phiên hiện tại, trả lời ngắn gọn bằng tiếng Việt.",
            checkpointer=InMemorySaver(),
        )
