"""Approach C on LangGraph, using the same MCP tools, prompt, schema and grader as the SDK agent.

Graph:   agent --(tool calls)--> tools --> agent
         agent --(AgentAnswer)--> grade --(problems, retries left)--> agent
                                        --(pass / out of retries)--> END

The control flow the SDK hides inside Runner.run is explicit here: every node, edge, retry
and limit is visible in this file. That is the trade-off the comparison is about.
"""
import asyncio
import json
import time
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from filinglens.agents.common import INSTRUCTIONS, AgentAnswer, verify
from filinglens.config import ANSWER_MODEL, MAX_RETRIES
from filinglens.guardrails import check_input, check_output
from filinglens.llm import Usage
from filinglens.mcp_server import calls_used, serve_in_background
from filinglens.pipelines.rag import Result
from filinglens.schemas import Answer

MAX_STEPS = 14  # LLM turns, same cap as max_turns in the SDK agent
FINAL = "AgentAnswer"


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_outputs: list[str]
    tool_names: list[str]
    steps: int
    retries: int
    final: dict | None
    log: list[str]


def _tool_text(result) -> str:
    parts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    return "\n".join(parts) if parts else json.dumps(result.structured_content or {})


def build_graph(client: Client, tool_specs: list[dict], usage: Usage):
    llm = ChatOpenAI(model=ANSWER_MODEL, reasoning={"effort": "low"}, use_responses_api=True, max_retries=3)
    llm = llm.bind_tools(tool_specs + [AgentAnswer], tool_choice="required")

    async def agent(state: State) -> dict:
        if state["steps"] >= MAX_STEPS:
            final = AgentAnswer(answer="Stopped: the step limit was reached before an answer was found.", found=False)
            return {"final": final.model_dump(), "log": state["log"] + ["max_steps"]}
        msg: AIMessage = await llm.ainvoke(state["messages"])
        um = msg.usage_metadata or {}
        usage.add(ANSWER_MODEL, um.get("input_tokens", 0), um.get("output_tokens", 0))
        return {"messages": [msg], "steps": state["steps"] + 1}

    async def tools(state: State) -> dict:
        msg = state["messages"][-1]
        out, outputs, names = [], list(state["tool_outputs"]), list(state["tool_names"])
        for call in msg.tool_calls:
            if call["name"] == FINAL:  # mixed with real calls: ignore the premature answer
                out.append(ToolMessage("Answer ignored: finish your tool calls first.", tool_call_id=call["id"]))
                continue
            try:
                text = _tool_text(await client.call_tool(call["name"], call["args"]))
            except Exception as e:  # surface tool errors to the model instead of crashing the run
                text = f"Tool error: {e}"
            outputs.append(text)
            names.append(call["name"])
            out.append(ToolMessage(text, tool_call_id=call["id"]))
        return {"messages": out, "tool_outputs": outputs, "tool_names": names}

    def grade(state: State) -> dict:
        call = state["messages"][-1].tool_calls[0]
        ans = AgentAnswer.model_validate(call["args"])
        problems = verify(ans, state["tool_outputs"])
        if not problems:
            return {"final": ans.model_dump(), "log": state["log"] + ["grader_pass"],
                    "messages": [ToolMessage("accepted", tool_call_id=call["id"])]}
        retries = state["retries"] + 1
        log = state["log"] + [f"grader_rejected: {'; '.join(problems)[:200]}"]
        if retries > MAX_RETRIES:
            final = AgentAnswer(answer="Abstaining: could not produce an answer grounded in the filings.", found=False)
            return {"final": final.model_dump(), "retries": retries, "log": log,
                    "messages": [ToolMessage("rejected; giving up", tool_call_id=call["id"])]}
        feedback = (f"Rejected by the verifier: {'; '.join(problems)}. Take numbers only from tool results "
                    "and compute with the calculate tool, then answer again.")
        return {"retries": retries, "log": log, "messages": [ToolMessage(feedback, tool_call_id=call["id"])]}

    def after_agent(state: State) -> str:
        if state.get("final"):
            return END
        calls = state["messages"][-1].tool_calls
        if len(calls) == 1 and calls[0]["name"] == FINAL:
            return "grade"
        return "tools"

    def after_grade(state: State) -> str:
        return END if state.get("final") else "agent"

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("grade", grade)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "grade", END])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("grade", after_grade, ["agent", END])
    return g.compile()


async def _specs(client: Client) -> list[dict]:
    listed = await client.list_tools()
    return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                              "parameters": t.input_schema}} for t in listed.tools]


async def _run(question: str) -> Result:
    t0, usage = time.perf_counter(), Usage()
    refusal = check_input(question)
    if refusal:
        return Result(approach="C_langgraph", answer=Answer(answer=refusal, found=False),
                      latency_s=time.perf_counter() - t0, flags=["input_refused"], steps=["input_guardrail"])
    url, run_id = serve_in_background(), uuid.uuid4().hex
    http = create_mcp_http_client(headers={"x-run-id": run_id})
    async with http, Client(streamable_http_client(url, http_client=http)) as client:
        graph = build_graph(client, await _specs(client), usage)
        state = await graph.ainvoke(
            {"messages": [SystemMessage(INSTRUCTIONS), HumanMessage(question)], "tool_outputs": [],
             "tool_names": [], "steps": 0, "retries": 0, "final": None, "log": []},
            {"recursion_limit": 4 * MAX_STEPS})
    final = AgentAnswer.model_validate(state["final"])
    flags = (["grader_retry"] if state["retries"] else []) + (["max_turns"] if "max_steps" in state["log"] else [])
    text, changed = check_output(final.answer)
    if changed:
        flags.append("output_sanitized")
    ans = Answer(answer=text, value=final.value, unit=final.unit, citations=final.citations, found=final.found)
    return Result(approach="C_langgraph", answer=ans, usage=usage.as_dict(), latency_s=time.perf_counter() - t0,
                  tool_calls=calls_used(run_id), flags=flags,
                  steps=state["log"] + [f"tools: {', '.join(state['tool_names'])}"],
                  contexts=[{"tool_output": o[:8000]} for o in state["tool_outputs"]][:12])


def answer_langgraph(question: str) -> Result:
    return asyncio.run(_run(question))


async def answer_langgraph_async(question: str) -> Result:
    return await _run(question)
