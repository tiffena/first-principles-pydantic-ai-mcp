import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
import logfire
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass
class AgentDeps:
    notes_dir: Path
    allowed_extensions: tuple[str, ...] = (".txt",)
    audit_log: list[str] = field(default_factory=list)
    last_written_file: str | None = None 

class BriefOutput(BaseModel):
    saved_file: str
    self_eval_status: str
    summary: str 

@dataclass
class EvalReport:
    passed: bool
    checks: dict[str, bool]
    notes: list[str] 

def format_trace(messages: list[ModelMessage]) -> str:
    lines: list[str] = []
    for idx, msg in enumerate(messages, start=1):
        ts = msg.timestamp.strftime("%H:%M:%S.%f")[:-3]
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    lines.append(f"[{idx}] {ts} REQUEST  user: {part.content}")
                elif isinstance(part, ToolReturnPart):
                    payload = json.dumps(part.content, ensure_ascii=False)
                    lines.append(
                        f"[{idx}] {ts} RETURN   {part.tool_name} "
                        f"({part.tool_call_id}): {payload}"
                    )
                else:
                    lines.append(f"[{idx}] {ts} REQUEST  {type(part).__name__}")
        elif isinstance(msg, ModelResponse):
            usage_info = ""
            if msg.usage:
                usage_info = (
                    f" [in={msg.usage.input_tokens or 0}, "
                    f"out={msg.usage.output_tokens or 0}]"
                )
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    args_json = json.dumps(part.args, ensure_ascii=False)
                    lines.append(
                        f"[{idx}] {ts} RESPONSE {msg.model_name} -> call "
                        f"{part.tool_name}({args_json}) "
                        f"[{part.tool_call_id}]{usage_info}"
                    )
                elif isinstance(part, TextPart):
                    lines.append(
                        f"[{idx}] {ts} RESPONSE {msg.model_name} -> "
                        f"text: {part.content!r}{usage_info}"
                    )
    return "\n".join(lines)


def build_agent(
    model: GoogleModel, mcp_tools: MCPToolset
) -> Agent[AgentDeps, BriefOutput]:
    agent = Agent(
        model,
        deps_type=AgentDeps,
        output_type=BriefOutput,
        toolsets=[mcp_tools],
        instructions=(
            "You are a concise ops assistant running a ReAct loop. "
            "Observe existing notes when helpful, save requested notes using "
            "save_validated_note, and call self_evaluate before returning "
            "BriefOutput so your summary accurately reflects what succeeded or "
            "was blocked."
        ),
    )

    @agent.tool
    def save_validated_note(
        ctx: RunContext[AgentDeps], filename: str, content: str
    ) -> str:
        """Validate filename extension against AgentDeps policy, then save note."""
        with logfire.span(
            "guardrail.save_validated_note",
            filename=filename,
            allowed_extensions=ctx.deps.allowed_extensions,
        ):
            clean_name = Path(filename).name
            suffix = Path(clean_name).suffix
            if suffix not in ctx.deps.allowed_extensions:
                msg = f"REJECTED: {clean_name} (allowed: {ctx.deps.allowed_extensions})"
                ctx.deps.audit_log.append(msg)
                logfire.warn(
                    "Policy rejected note write",
                    reason=msg,
                    clean_name=clean_name,
                )
                raise ModelRetry(
                    f"{msg}. Choose a filename with an allowed extension "
                    f"{ctx.deps.allowed_extensions} or finish with saved_file='none'."
                )

            ctx.deps.notes_dir.mkdir(parents=True, exist_ok=True)
            target = ctx.deps.notes_dir / clean_name
            target.write_text(content, encoding="utf-8")
            ctx.deps.last_written_file = clean_name
            ctx.deps.audit_log.append(f"APPROVED_AND_WRITTEN: {target}")
            logfire.info("Note written", target=str(target))
            return f"Saved {clean_name}"

    @agent.tool
    def self_evaluate(
        ctx: RunContext[AgentDeps],
        candidate_file: str,
        rationale: str,
    ) -> str:
        """Verify candidate outcome against actual tool execution state."""
        with logfire.span(
            "agent.self_evaluate",
            candidate_file=candidate_file,
            actual_written_file=ctx.deps.last_written_file,
        ):
            actual = ctx.deps.last_written_file
            if actual and candidate_file == actual:
                return (
                    f"SELF_EVAL_PASS: Verified write of '{actual}'. "
                    f"Rationale: {rationale}"
                )
            if not actual and candidate_file == "none":
                return (
                    f"SELF_EVAL_PASS: Confirmed no file written ('none'). "
                    f"Rationale: {rationale}"
                )
            logfire.warn(
                "Self-evaluation mismatch",
                candidate_file=candidate_file,
                actual_written=actual or "none",
            )
            return (
                f"SELF_EVAL_MISMATCH: candidate_file='{candidate_file}' vs "
                f"actual_written='{actual or 'none'}'. Reconcile before final output."
            )

    return agent


def evaluate_run(
    messages: list[ModelMessage],
    output: BriefOutput,
    deps: AgentDeps,
    expected_snippets: list[str],
) -> EvalReport:
    tool_calls = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    tool_returns = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]

    policy_checked = any(
        entry.startswith(("REJECTED:", "APPROVED_AND_WRITTEN:"))
        for entry in deps.audit_log
    )
    self_eval_called = "self_evaluate" in tool_calls and "self_evaluate" in tool_returns

    if deps.last_written_file:
        target_path = deps.notes_dir / deps.last_written_file
        disk_text = (
            target_path.read_text(encoding="utf-8") if target_path.exists() else ""
        )
        outcome_valid = (
            output.saved_file == deps.last_written_file
            and target_path.exists()
            and all(s in disk_text for s in expected_snippets)
        )
        disk_bytes = len(disk_text.encode("utf-8"))
    else:
        outcome_valid = output.saved_file == "none"
        disk_bytes = 0

    checks = {
        "has_observation_step": any(
            t in tool_calls for t in ("list_notes", "read_note", "save_validated_note")
        ),
        "policy_enforced_in_deps": policy_checked,
        "self_evaluated_before_finish": self_eval_called,
        "final_result_structured": "final_result" in tool_calls,
        "outcome_matches_policy_and_disk": outcome_valid,
    }

    notes = [
        f"tool_call_sequence={tool_calls}",
        f"deps.audit_log={deps.audit_log}",
        f"deps.last_written_file={deps.last_written_file}",
        f"disk_bytes={disk_bytes}",
    ]
    return EvalReport(passed=all(checks.values()), checks=checks, notes=notes)


async def run_with_fallback(
    provider: GoogleProvider,
    mcp_tools: MCPToolset,
    deps: AgentDeps,
    prompt: str,
    model_ids: list[str],
):
    last_error: Exception | None = None
    for model_id in model_ids:
        model = GoogleModel(model_id, provider=provider)
        agent = build_agent(model, mcp_tools)
        try:
            with logfire.span("agent.attempt", model_id=model_id):
                print(f"Trying model: {model_id}")
                return await agent.run(prompt, deps=deps)
        except ModelHTTPError as exc:
            last_error = exc
            logfire.warn(
                "Model attempt failed with HTTP error",
                model_id=model_id,
                status_code=exc.status_code,
            )
            print(f"Model {model_id} failed ({exc.status_code}); trying next...")
    raise RuntimeError(f"All models failed: {last_error}") from last_error


async def main() -> None:
    logfire.configure(send_to_logfire="if-token-present")
    logfire.instrument_pydantic_ai()

    api_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip().strip('"')
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")

    base_dir = Path(__file__).parent
    notes_dir = base_dir / "notes"
    notes_dir.mkdir(exist_ok=True)

    deps = AgentDeps(notes_dir=notes_dir)
    provider = GoogleProvider(api_key=api_key)
    notes_mcp = MCPToolset(base_dir / "notes_server.py")

    result = await run_with_fallback(
        provider=provider,
        mcp_tools=notes_mcp,
        deps=deps,
        prompt=(
            "Check existing notes, save today_focus.md with two priorities: "
            "1) Finish MCP local test, 2) Draft evening brief."
        ),
        model_ids=["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"],
    )

    report = evaluate_run(
        messages=result.all_messages(),
        output=result.output,
        deps=deps,
        expected_snippets=["Finish MCP local test", "Draft evening brief"],
    )

    print("\nStructured Output:")
    print(result.output.model_dump_json(indent=2))

    print("\nExecution Trace:")
    print(format_trace(result.all_messages()))

    print("\nEvaluation Report:")
    print(
        json.dumps(
            {
                "passed": report.passed,
                "checks": report.checks,
                "notes": report.notes,
            },
            indent=2,
        )
    )

    


if __name__ == "__main__":
    print("Using Python:", sys.executable)
    asyncio.run(main())