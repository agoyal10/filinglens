"""Approach C on the OpenAI Agents SDK, with tools served over MCP.

Loop: the agent plans, calls MCP tools (search / SQL / line items / calculate) and returns a
typed AgentAnswer. An output guardrail runs the deterministic grader; if it trips, the run is
retried with the grader's feedback, at most MAX_RETRIES times. The tool budget is enforced by
the MCP server; max_turns is a second safety net.
"""
import asyncio
import time
import uuid
from dataclasses import dataclass, field

from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    RunHooks,
    Runner,
    SQLiteSession,
    output_guardrail,
)
from agents.exceptions import MaxTurnsExceeded
from agents.mcp import MCPServerStreamableHttp
from openai.types.shared import Reasoning

from filinglens.agents.common import INSTRUCTIONS, AgentAnswer, verify
from filinglens.config import ANSWER_MODEL, INDEX, MAX_RETRIES
from filinglens.guardrails import check_input, check_output
from filinglens.llm import Usage
from filinglens.mcp_server import calls_used, serve_in_background
from filinglens.pipelines.rag import Result
from filinglens.schemas import Answer


@dataclass
class RunState:
    tool_outputs: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)


class Recorder(RunHooks[RunState]):
    async def on_tool_end(self, context, agent, tool, result) -> None:
        context.context.tool_outputs.append(str(result))
        context.context.tool_names.append(tool.name)


@output_guardrail
async def grounding_guardrail(ctx: RunContextWrapper[RunState], agent: Agent, output: AgentAnswer) -> GuardrailFunctionOutput:
    problems = verify(output, ctx.context.tool_outputs)
    return GuardrailFunctionOutput(output_info=problems, tripwire_triggered=bool(problems))


def _agent(server: MCPServerStreamableHttp) -> Agent:
    return Agent(name="FilingLens", instructions=INSTRUCTIONS, model=ANSWER_MODEL,
                 model_settings=ModelSettings(reasoning=Reasoning(effort="low")),
                 mcp_servers=[server], output_type=AgentAnswer, output_guardrails=[grounding_guardrail])


def _usage_from(result, usage: Usage) -> None:
    for resp in result.raw_responses:
        u = resp.usage
        usage.add(ANSWER_MODEL, u.input_tokens, u.output_tokens)


async def _run(question: str, session_id: str | None = None) -> Result:
    t0, usage, steps, flags = time.perf_counter(), Usage(), [], []
    refusal = check_input(question)
    if refusal:
        return Result(approach="C_agents_sdk", answer=Answer(answer=refusal, found=False),
                      latency_s=time.perf_counter() - t0, flags=["input_refused"], steps=["input_guardrail"])
    url = serve_in_background()
    run_id = uuid.uuid4().hex
    session = SQLiteSession(session_id, str(INDEX / "sessions.sqlite")) if session_id else None
    state = RunState()
    prompt, final, retries = question, None, 0
    async with MCPServerStreamableHttp(params={"url": url, "headers": {"x-run-id": run_id}, "timeout": 60},
                                       cache_tools_list=True, client_session_timeout_seconds=60) as server:
        agent = _agent(server)
        while True:
            try:
                result = await Runner.run(agent, prompt, context=state, hooks=Recorder(), max_turns=14, session=session)
                _usage_from(result, usage)
                final = result.final_output
                steps.append("run_ok")
                break
            except OutputGuardrailTripwireTriggered as e:
                problems = e.guardrail_result.output.output_info
                flags.append("grader_retry")
                steps.append(f"grader_rejected: {'; '.join(problems)[:200]}")
                retries += 1
                if retries > MAX_RETRIES:
                    final = AgentAnswer(answer="Abstaining: could not produce an answer grounded in the filings.", found=False)
                    break
                prompt = (f"{question}\n\nYour previous answer was rejected by the verifier: {'; '.join(problems)}. "
                          "Fix this: take numbers only from tool results and compute with the calculate tool.")
            except MaxTurnsExceeded:
                flags.append("max_turns")
                final = AgentAnswer(answer="Stopped: the step limit was reached before an answer was found.", found=False)
                break
    text, changed = check_output(final.answer)
    if changed:
        flags.append("output_sanitized")
    ans = Answer(answer=text, value=final.value, unit=final.unit, citations=final.citations, found=final.found)
    return Result(approach="C_agents_sdk", answer=ans, usage=usage.as_dict(), latency_s=time.perf_counter() - t0,
                  tool_calls=calls_used(run_id), flags=flags,
                  steps=steps + [f"tools: {', '.join(state.tool_names)}"],
                  contexts=[{"tool_output": o[:8000]} for o in state.tool_outputs][:12])


def answer_agent_sdk(question: str, session_id: str | None = None) -> Result:
    return asyncio.run(_run(question, session_id))


async def answer_agent_sdk_async(question: str, session_id: str | None = None) -> Result:
    return await _run(question, session_id)
