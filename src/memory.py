"""Multi-turn conversation memory wrapping LangChain ConversationBufferMemory.

Compatible with LangChain 0.2/0.3 (`langchain.memory`) and 1.x (`langchain_classic`),
with a lightweight in-memory buffer fallback if LangChain memory is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass


def _load_buffer_memory_class():
    for module_path in ("langchain.memory", "langchain_classic.memory"):
        try:
            mod = __import__(module_path, fromlist=["ConversationBufferMemory"])
            return mod.ConversationBufferMemory
        except ImportError:
            continue
    return None


_LCBufferMemory = _load_buffer_memory_class()


@dataclass
class ChatTurn:
    """Single user/assistant exchange."""

    user: str
    assistant: str


class SessionMemory:
    """Session-scoped conversation buffer with bounded turn history."""

    def __init__(self, max_turns: int = 8) -> None:
        self.max_turns = max(1, max_turns)
        self._turns: list[ChatTurn] = []
        self._lc_memory = (
            _LCBufferMemory(
                memory_key="chat_history",
                input_key="question",
                output_key="answer",
                return_messages=False,
            )
            if _LCBufferMemory is not None
            else None
        )

    @property
    def backend_name(self) -> str:
        return (
            "LangChain ConversationBufferMemory"
            if self._lc_memory is not None
            else "ConversationBufferMemory (local buffer)"
        )

    def add_exchange(self, user_message: str, assistant_message: str) -> None:
        """Record a user query and assistant answer."""
        self._turns.append(ChatTurn(user=user_message, assistant=assistant_message))
        if self._lc_memory is not None:
            self._lc_memory.save_context(
                {"question": user_message},
                {"answer": assistant_message},
            )
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]

    def get_turns(self) -> list[ChatTurn]:
        """Return bounded list of recent conversation turns."""
        return list(self._turns)

    def format_history(self, last_n: int | None = None) -> str:
        """Format conversation history as plain text for LLM prompting."""
        turns = self._turns[-last_n:] if last_n else self._turns
        if not turns:
            return "No prior conversation."
        lines: list[str] = []
        for turn in turns:
            lines.append(f"User: {turn.user}")
            lines.append(f"Assistant: {turn.assistant}")
        return "\n".join(lines)

    def last_user_query(self) -> str:
        """Return the most recent user message, or empty string."""
        return self._turns[-1].user if self._turns else ""

    def clear(self) -> None:
        """Reset conversation history for the session."""
        self._turns.clear()
        if self._lc_memory is not None:
            self._lc_memory.clear()

    def __len__(self) -> int:
        return len(self._turns)
