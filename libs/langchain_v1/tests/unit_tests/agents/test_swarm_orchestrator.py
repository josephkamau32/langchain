"""Unit tests for the Agent Swarm Orchestrator.

These tests use mock agents (``RunnableLambda``) to avoid any
network calls while validating routing, streaming, delegation,
and max-rounds enforcement.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from langchain.agents.swarm_orchestrator import (
    create_swarm_orchestrator,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _agent_1_fn(state: dict[str, Any]) -> dict[str, Any]:
    """Dummy agent that always replies with 'Agent 1 response'."""
    return {"messages": [AIMessage(content="Agent 1 response")]}


def _agent_2_fn(state: dict[str, Any]) -> dict[str, Any]:
    """Dummy agent that always replies with 'Agent 2 response'."""
    return {"messages": [AIMessage(content="Agent 2 response")]}


@pytest.fixture
def agent_1() -> RunnableLambda[Any, Any]:
    """Return a ``RunnableLambda`` wrapping ``_agent_1_fn``."""
    return RunnableLambda(_agent_1_fn).with_config({"run_name": "agent_1"})


@pytest.fixture
def agent_2() -> RunnableLambda[Any, Any]:
    """Return a ``RunnableLambda`` wrapping ``_agent_2_fn``."""
    return RunnableLambda(_agent_2_fn).with_config({"run_name": "agent_2"})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSwarmOrchestratorHappyPath:
    """Happy-path test with two dummy agents."""

    def test_two_agents_sequential(
        self,
        agent_1: RunnableLambda[Any, Any],
        agent_2: RunnableLambda[Any, Any],
    ) -> None:
        """Router sends work to agent_1, then agent_2, then finishes."""

        def _policy(state: dict[str, Any]) -> str:
            messages = state.get("messages", [])
            if not messages:
                return "agent_1"
            last = messages[-1]
            if "Agent 1" in last.content:
                return "agent_2"
            if "Agent 2" in last.content:
                return "FINISH"
            return "agent_1"

        swarm = create_swarm_orchestrator(
            agents=[agent_1, agent_2],
            delegation_policy=_policy,
            max_rounds=5,
        )

        result = swarm.invoke({"messages": [HumanMessage(content="Hello")]})

        assert "messages" in result
        msgs = result["messages"]
        # Human -> Agent 1 -> Agent 2
        assert len(msgs) == 3
        assert "Hello" in msgs[0].content
        assert "Agent 1 response" in msgs[1].content
        assert "Agent 2 response" in msgs[2].content


class TestDelegationPolicy:
    """Verifies the router honours delegation_policy."""

    def test_custom_policy_picks_correct_agent(
        self,
        agent_1: RunnableLambda[Any, Any],
        agent_2: RunnableLambda[Any, Any],
    ) -> None:
        """A policy that always picks agent_2 should skip agent_1."""

        def _always_agent_2(state: dict[str, Any]) -> str:
            msgs = state.get("messages", [])
            if any("Agent 2" in m.content for m in msgs):
                return "FINISH"
            return "agent_2"

        swarm = create_swarm_orchestrator(
            agents=[agent_1, agent_2],
            delegation_policy=_always_agent_2,
            max_rounds=5,
        )

        result = swarm.invoke({"messages": [HumanMessage(content="Go")]})

        msgs = result["messages"]
        # Only agent_2 should have responded.
        assert any("Agent 2 response" in m.content for m in msgs)
        assert not any("Agent 1 response" in m.content for m in msgs)

    def test_invalid_policy_raises(
        self,
        agent_1: RunnableLambda[Any, Any],
    ) -> None:
        """Passing a non-callable / non-string raises ValueError."""
        with pytest.raises(ValueError, match="callable"):
            create_swarm_orchestrator(
                agents=[agent_1],
                delegation_policy=42,  # type: ignore[arg-type]
            )


class TestStreaming:
    """Streaming output via ``astream``."""

    @pytest.mark.asyncio
    async def test_astream_produces_chunks(
        self,
        agent_1: RunnableLambda[Any, Any],
    ) -> None:
        """Astream should yield at least one chunk with agent output."""

        def _policy(state: dict[str, Any]) -> str:
            msgs = state.get("messages", [])
            if any("Agent 1" in m.content for m in msgs):
                return "FINISH"
            return "agent_1"

        swarm = create_swarm_orchestrator(
            agents=[agent_1],
            delegation_policy=_policy,
        )

        chunks: list[dict[str, Any]] = [
            chunk async for chunk in swarm.astream({"messages": [HumanMessage(content="Hi")]})
        ]

        assert len(chunks) >= 1

        # At least one chunk must contain agent_1's output
        found = any(
            "agent_1" in c
            and any("Agent 1 response" in m.content for m in c["agent_1"].get("messages", []))
            for c in chunks
        )
        assert found


class TestMaxRoundsEnforcement:
    """``max_rounds`` must actually cap iterations."""

    def test_stops_after_max_rounds(
        self,
        agent_1: RunnableLambda[Any, Any],
    ) -> None:
        """An infinite-loop policy must be stopped by max_rounds."""

        def _infinite(state: dict[str, Any]) -> str:
            return "agent_1"

        swarm = create_swarm_orchestrator(
            agents=[agent_1],
            delegation_policy=_infinite,
            max_rounds=3,
        )

        result = swarm.invoke({"messages": [HumanMessage(content="Hi")]})

        # With max_rounds=3 the router allows at most 3
        # agent invocations, so we expect at most 4 messages
        # (1 human + 3 agent responses).
        msgs = result["messages"]
        agent_msgs = [m for m in msgs if isinstance(m, AIMessage)]
        assert len(agent_msgs) <= 3

    def test_max_rounds_validation(
        self,
        agent_1: RunnableLambda[Any, Any],
    ) -> None:
        """max_rounds < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="max_rounds"):
            create_swarm_orchestrator(
                agents=[agent_1],
                delegation_policy=lambda s: "FINISH",
                max_rounds=0,
            )
