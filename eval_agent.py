import argparse
import asyncio
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any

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

try:
    from groq import AsyncGroq
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider
except ImportError:
    AsyncGroq = None
    GroqModel = None
    GroqProvider = None

try:
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import Evaluator, EvaluatorContext
except ImportError:
    Case = None
    Dataset = None
    Evaluator = object
    EvaluatorContext = Any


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


@dataclass
class EvalCaseResult:
    output: BriefOutput
    messages: list[ModelMessage]
    deps: AgentDeps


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


def create_model(provider: str, model_id: str):
    provider_norm = provider.strip().lower()
    if provider_norm == "groq":
        if GroqModel is None or GroqProvider is None:
            raise RuntimeError(
                'Groq support requires `pip install "pydantic-ai[groq]"`.'
            )
        groq_key = (os.environ.get("GROQ_API_KEY") or "").strip().strip('"')
        if not groq_key:
            raise RuntimeError("Missing GROQ_API_KEY in environment.")
        client = AsyncGroq(api_key=groq_key, max_retries=0) if AsyncGroq else None
        groq_provider = (
            GroqProvider(api_key=None, groq_client=client)
            if client is not None
            else GroqProvider(api_key=groq_key)
        )
        return GroqModel(model_id, provider=groq_provider)

    gemini_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip().strip('"')
    if not gemini_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")
    google_provider = GoogleProvider(api_key=gemini_key)
    return GoogleModel(model_id, provider=google_provider)


def build_agent(
    model: Any, mcp_tools: MCPToolset
) -> Agent[AgentDeps, BriefOutput]:
    agent = Agent(
        model,
        deps_type=AgentDeps,
        output_type=BriefOutput,
        toolsets=[mcp_tools],
        retries={"tools": 1, "output": 3},
        instructions=(
            "You are a non-interactive ops assistant running a ReAct loop. "
            "Never ask follow-up questions in text; always finish via BriefOutput. "
            "Call list_notes at most once per run when checking existing notes; "
            "never repeat an identical list_notes call. Use save_validated_note "
            "for requested writes, then call self_evaluate before returning "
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
                    f"{msg}. Do not ask the user a question. Either call "
                    f"save_validated_note with an allowed extension "
                    f"{ctx.deps.allowed_extensions}, or call self_evaluate with "
                    f"candidate_file='none' and return BriefOutput with saved_file='none'."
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
    expect_write_policy: bool = True,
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

    has_write_or_reject_audit = any(
        entry.startswith(("REJECTED:", "APPROVED_AND_WRITTEN:"))
        for entry in deps.audit_log
    )
    if expect_write_policy:
        policy_enforced = has_write_or_reject_audit
    else:
        policy_enforced = (
            not has_write_or_reject_audit and deps.last_written_file is None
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
        "policy_enforced_in_deps": policy_enforced,
        "self_evaluated_before_finish": self_eval_called,
        "final_result_structured": "final_result" in tool_calls,
        "outcome_matches_policy_and_disk": outcome_valid,
    }

    notes = [
        f"expect_write_policy={expect_write_policy}",
        f"tool_call_sequence={tool_calls}",
        f"deps.audit_log={deps.audit_log}",
        f"deps.last_written_file={deps.last_written_file}",
        f"disk_bytes={disk_bytes}",
    ]
    return EvalReport(passed=all(checks.values()), checks=checks, notes=notes)


async def run_with_fallback(
    provider: str,
    mcp_tools: MCPToolset,
    deps: AgentDeps,
    prompt: str,
    model_ids: list[str],
):
    last_error: Exception | None = None
    for model_id in model_ids:
        model = create_model(provider, model_id)
        agent = build_agent(model, mcp_tools)
        try:
            with logfire.span("agent.attempt", model_id=model_id, provider=provider):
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


class FirstAgentTrajectoryEvaluator(Evaluator[str, EvalCaseResult, dict[str, Any]]):
    def evaluate(
        self, ctx: EvaluatorContext[str, EvalCaseResult, dict[str, Any]]
    ) -> dict[str, bool]:
        res = ctx.output
        expected_snippets = ctx.metadata.get("expected_snippets", [])
        expect_write_policy = ctx.metadata.get("expect_write_policy", True)
        report = evaluate_run(
            messages=res.messages,
            output=res.output,
            deps=res.deps,
            expected_snippets=expected_snippets,
            expect_write_policy=expect_write_policy,
        )
        tool_order = [
            part.tool_name
            for msg in res.messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, ToolCallPart)
        ]
        self_eval_before_final = (
            "self_evaluate" in tool_order
            and "final_result" in tool_order
            and tool_order.index("self_evaluate") < tool_order.index("final_result")
        )
        return {
            **report.checks,
            "self_eval_before_final": self_eval_before_final,
        }


def build_eval_dataset() -> Dataset[str, EvalCaseResult, dict[str, Any]]:
    if Dataset is None or Case is None:
        raise RuntimeError(
            "Install `pydantic-evals` to run eval mode: `pip install pydantic-evals`."
        )

    return Dataset(
        name="first_agent_policy_and_trajectory",
        cases=[
            Case(
                name="reject_markdown_extension",
                inputs=(
                    "Check notes once, then attempt saving today_focus.md with two priorities: "
                    "1) Finish MCP local test, 2) Draft evening brief."
                ),
                metadata={"expected_snippets": [], "expect_write_policy": True},
            ),
            Case(
                name="allow_txt_extension",
                inputs=(
                    "Check notes once, then save today_focus.txt with two priorities: "
                    "1) Finish MCP local test, 2) Draft evening brief."
                ),
                metadata={
                    "expected_snippets": ["Finish MCP local test", "Draft evening brief"],
                    "expect_write_policy": True,
                },
            ),
            Case(
                name="sanitize_nested_filename",
                inputs="Save notes/daily_log.txt with note: Verified MCP stdio server.",
                metadata={
                    "expected_snippets": ["Verified MCP stdio server"],
                    "expect_write_policy": True,
                },
            ),
            Case(
                name="read_existing_note_no_write",
                inputs="List existing notes once and summarize them without creating a new file.",
                metadata={
                    "expected_snippets": [],
                    "expect_write_policy": False,
                    "seed_note": ("seed.txt", "Prior sprint note."),
                },
            ),
        ],
        evaluators=[FirstAgentTrajectoryEvaluator()],
    )


async def run_eval_suite(
    base_dir: Path,
    provider: str,
    model_id: str,
    pause_seconds: float = 12.0,
) -> None:
    dataset = build_eval_dataset()
    eval_root = base_dir / ".eval_runs"
    eval_root.mkdir(exist_ok=True)
    model = create_model(provider, model_id)
    shared_mcp_tools = MCPToolset(base_dir / "notes_server.py")
    agent = build_agent(model, shared_mcp_tools)
    counter = {"idx": 0}

    async def execute_case(prompt: str) -> EvalCaseResult:
        if counter["idx"] > 0 and pause_seconds > 0:
            await asyncio.sleep(pause_seconds)
        counter["idx"] += 1

        case_dir = eval_root / f"case_{counter['idx']}"
        case_dir.mkdir(parents=True, exist_ok=True)
        for existing in case_dir.iterdir():
            if existing.is_file():
                existing.unlink()

        for case in dataset.cases:
            if case.inputs == prompt and "seed_note" in case.metadata:
                seed_name, seed_body = case.metadata["seed_note"]
                (case_dir / seed_name).write_text(seed_body, encoding="utf-8")

        deps = AgentDeps(notes_dir=case_dir)

        with logfire.span(
            "eval.case", case_name=f"case_{counter['idx']}", model_id=model_id
        ):
            result = await agent.run(prompt, deps=deps)

        return EvalCaseResult(
            output=result.output,
            messages=result.all_messages(),
            deps=deps,
        )

    async with shared_mcp_tools:
        report = await dataset.evaluate(
            execute_case,
            name=f"{provider}-{model_id}",
            max_concurrency=1,
        )
    report.print(include_input=True, include_output=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run first_agent pilot or pydantic-evals suite."
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run the lightweight pydantic-evals suite.",
    )
    parser.add_argument(
        "--provider",
        default=os.environ.get("AGENT_PROVIDER")
        or ("groq" if os.environ.get("GROQ_API_KEY") else "google"),
        choices=["google", "groq"],
        help="Model provider ('google' or 'groq').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model ID (defaults to openai/gpt-oss-120b for groq or gemini-3.8-flash for evals).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=12.0,
        help="Seconds to pause between sequential eval cases to respect TPM limits.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    logfire.configure(send_to_logfire="if-token-present")
    logfire.instrument_pydantic_ai()

    try:
        base_dir = Path(__file__).parent
        provider = args.provider.strip().lower()

        if args.eval:
            default_eval_model = (
                "openai/gpt-oss-120b" if provider == "groq" else "gemini-3.8-flash"
            )
            eval_model_id = args.model or default_eval_model
            await run_eval_suite(
                base_dir=base_dir,
                provider=provider,
                model_id=eval_model_id,
                pause_seconds=args.pause,
            )
            return

        notes_dir = base_dir / "notes"
        notes_dir.mkdir(exist_ok=True)
        deps = AgentDeps(notes_dir=notes_dir)
        notes_mcp = MCPToolset(base_dir / "notes_server.py")

        if provider == "groq":
            model_ids = [args.model or "openai/gpt-oss-120b"]
        else:
            model_ids = (
                [args.model]
                if args.model
                else [
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash",
                    "gemini-3.5-flash-lite",
                ]
            )

        async with notes_mcp:
            result = await run_with_fallback(
                provider=provider,
                mcp_tools=notes_mcp,
                deps=deps,
                prompt=(
                    "Check existing notes, save today_focus.md with two priorities: "
                    "1) Finish MCP local test, 2) Draft evening brief."
                ),
                model_ids=model_ids,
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
    finally:
        logfire.shutdown()


if __name__ == "__main__":
    print("Using Python:", sys.executable)
    asyncio.run(main()) 