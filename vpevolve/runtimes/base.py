"""Runtime interface for hosting the VPE harness on a tool-calling agent."""

from typing import Any, Callable, Protocol


class SessionCallLimit(RuntimeError):
    pass


class AgentRuntime(Protocol):
    def count_tokens(self, role: str, text: str) -> int: ...

    def run(
        self,
        role: str,
        invocation: str,
        prompt: str,
        system: str,
        tools: list[dict[str, Any]],
        dispatch: Callable[[str, dict[str, Any]], Any],
        *,
        final_prompt: str | None = None,
    ) -> str: ...
