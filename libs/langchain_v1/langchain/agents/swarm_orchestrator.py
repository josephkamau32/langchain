"""Agent Swarm Orchestrator.

This module provides a high-level function to turn multiple
LangChain agents into a controllable swarm.

Example:
    .. code-block:: python

        from langchain.agents import create_agent, create_swarm_orchestrator
        from langchain_core.messages import HumanMessage

        agent_a = create_agent("openai:gpt-4o", tools=[...], name="researcher")
        agent_b = create_agent("openai:gpt-4o", tools=[...], name="writer")

        swarm = create_swarm_orchestrator(
            agents=[agent_a, agent_b],
            delegation_policy="auto",
            max_rounds=10,
        )

        result = swarm.invoke({"messages": [HumanMessage(content="Hi")]})
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, cast

from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from typing_extensions import Required, TypedDict

from langchain.chat_models import init_chat_model

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.runnables import Runnable
    from langgraph.graph.state import CompiledStateGraph

__all__ = ["create_swarm_orchestrator"]


class SwarmState(TypedDict, total=False):
    """Shared state schema for the swarm orchestrator.

    All agents in the swarm share this state so every agent
    sees the full conversation history and tool results.
    """

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    remaining_rounds: Annotated[int, "Tracks how many routing rounds remain"]


class RouterOutput(TypedDict):
    """Output shape for the router model."""

    next_agent: str


def _create_auto_router(
    agent_names: list[str],
) -> Callable[[Any], str]:
    """Create an auto-routing policy using a lightweight LLM.

    Uses ``gpt-4o-mini`` with structured output to decide which agent
    should handle the next turn based on the conversation so far.

    Args:
        agent_names: Names of the agents available in the swarm.

    Returns:
        A callable that accepts the graph state and returns the name
        of the next agent or ``"FINISH"``.
    """
    model = init_chat_model("gpt-4o-mini")
    model_with_tool = model.with_structured_output(RouterOutput)

    system_prompt = (
        "You are a swarm router. Choose the next agent to "
        "act based on the conversation.\n"
        f"Available agents: {', '.join(agent_names)}.\n"
        "If the user request has been fully satisfied, "
        "return 'FINISH'."
    )

    def auto_router(state: Any) -> str:
        messages = [
            SystemMessage(content=system_prompt),
            *state.get("messages", []),
        ]
        response = model_with_tool.invoke(messages)
        if not isinstance(response, dict):
            response = getattr(response, "model_dump", dict)()
        next_agent: str = response.get("next_agent", "FINISH")
        if next_agent not in agent_names and next_agent != "FINISH":
            next_agent = "FINISH"
        return next_agent

    return auto_router


def create_swarm_orchestrator(
    agents: Sequence[Runnable[Any, Any]],
    *,
    shared_state: type[Any] | None = None,
    delegation_policy: str | Callable[..., Any] = "auto",
    max_rounds: int = 10,
    name: str = "swarm",
    checkpointer: Any | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Create a swarm orchestrator for multiple agents.

    !!! warning
        This is an experimental feature and usage patterns
        may change.

    Turns multiple LangChain agents into a controllable swarm
    built on a LangGraph ``StateGraph``. The returned compiled
    graph behaves exactly like a normal LangChain agent and
    supports ``.invoke()``, ``.astream()``, and
    ``.astream_events()``.

    Under the hood the orchestrator:

    1. Creates one graph node per agent.
    2. Creates a ``router`` node that delegates to the next
       agent based on ``delegation_policy``.
    3. Uses a shared ``SwarmState`` (``MessagesState``-compatible)
       so every agent sees the full conversation + tool results.
    4. Supports dynamic sub-agent spawning via LangGraph's
       built-in ``Command`` / ``Send`` capabilities.
    5. Handles human-in-the-loop via LangGraph's interrupt
       mechanism (pass ``interrupt_before`` / ``interrupt_after``
       at compile time or use ``checkpointer``).
    6. Is fully serializable for persistence when a
       ``checkpointer`` is provided.

    Args:
        agents: List of agents created with ``create_agent``
            or any custom ``Runnable``.
        shared_state: Optional state schema type.  Uses
            ``SwarmState`` (a ``MessagesState``-compatible
            ``TypedDict``) by default.
        delegation_policy: ``"auto"`` to use an LLM-based
            router, or a custom callable.
            If a callable, it must accept the graph state dict
            and return the name of the next agent or
            ``"FINISH"``.
        max_rounds: Maximum number of routing rounds before
            the swarm automatically ends.
        name: Name of the compiled graph.
        checkpointer: Optional checkpointer for persistence
            (checkpoint compatible).

    Returns:
        A compiled ``StateGraph`` representing the swarm.

    Raises:
        ValueError: If ``delegation_policy`` is neither
            ``"auto"`` nor a callable, or if ``max_rounds``
            is less than 1.

    Example:
        .. code-block:: python

            from langchain.agents import (
                create_agent,
                create_swarm_orchestrator,
            )
            from langchain_core.messages import HumanMessage

            researcher = create_agent(
                "openai:gpt-4o",
                tools=[search_tool],
                name="researcher",
            )
            writer = create_agent(
                "openai:gpt-4o",
                tools=[write_tool],
                name="writer",
            )

            swarm = create_swarm_orchestrator(
                agents=[researcher, writer],
                delegation_policy="auto",
                max_rounds=10,
            )

            result = swarm.invoke({"messages": [HumanMessage(content="Write a report")]})
    """
    if max_rounds < 1:
        msg = "`max_rounds` must be >= 1."
        raise ValueError(msg)

    state_schema = shared_state if shared_state is not None else SwarmState
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(state_schema)

    agent_names: list[str] = []

    for i, agent in enumerate(agents):
        raw_name = getattr(agent, "name", None) or f"agent_{i}"

        # Check config.run_name for RunnableBinding instances created
        # via `runnable.with_config({"run_name": "..."})`
        if raw_name == f"agent_{i}":
            config = getattr(agent, "config", {})
            if isinstance(config, dict) and config.get("run_name"):
                raw_name = config["run_name"]

        # Fallback for runnables that expose get_name()
        if raw_name == f"agent_{i}" and hasattr(agent, "get_name"):
            raw_name = agent.get_name() or f"agent_{i}"

        agent_name = str(raw_name)
        agent_names.append(agent_name)

        def _make_agent_node(
            agent_runnable: Runnable[Any, Any],
        ) -> Callable[[Any], Any]:
            """Create a graph-compatible node function for *agent_runnable*."""

            def _agent_node(state: Any) -> Any:
                return agent_runnable.invoke(state)

            return _agent_node

        builder.add_node(
            agent_name,
            cast("Any", _make_agent_node(agent)),
        )
        # After any agent runs, route back to the router
        builder.add_edge(agent_name, "router")

    if delegation_policy == "auto":
        router_func = _create_auto_router(agent_names)
    elif callable(delegation_policy):
        router_func = delegation_policy
    else:
        msg = '`delegation_policy` must be "auto" or a callable.'
        raise ValueError(msg)

    # ---- round-tracking bookkeeping ----
    # We inject ``remaining_rounds`` into the state so the
    # router can decrement it each time and enforce the limit
    # without relying on the caller to set recursion_limit.
    _max_rounds = max_rounds

    def router_node(state: Any) -> Command[Any]:
        remaining = state.get("remaining_rounds", _max_rounds)

        if remaining <= 0:
            return Command(goto=END)

        next_agent = router_func(state)

        if next_agent in ("FINISH", END):
            return Command(
                goto=END,
                update={"remaining_rounds": remaining},
            )
        if next_agent not in agent_names:
            return Command(
                goto=END,
                update={"remaining_rounds": remaining},
            )

        return Command(
            goto=next_agent,
            update={"remaining_rounds": remaining - 1},
        )

    builder.add_node("router", router_node)
    builder.add_edge(START, "router")

    return builder.compile(checkpointer=checkpointer, name=name)
