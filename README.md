 
# Building Your First AI Agent and MCP Server from First Principles (with PydanticAI) and Instrumenting with Logfire

Companion code for [Building Your First AI Agent and MCP Server from First Principles (with PydanticAI)](https://tiffena.me/blog/ai-infrastructure/first-principles-ai-agent-mcp-server-pydantic-ai/) and its [observability sequel](https://tiffena.me/blog/ai-infrastructure/instrumenting-first-principles-agent-logfire-mlflow-langfuse-langsmith/). A minimal Python tutorial demonstrating how ReAct loops, local MCP `stdio` servers, typed dependencies, deterministic guardrails, in-loop self-evaluation, and OpenTelemetry observability work on the wire without heavy framework abstractions.

## Repository Structure

```text
.
├── notes_server.py      # Local MCP server (v2.x) exposing list_notes, read_note, and write_note over stdio
├── agent.py             # Baseline PydanticAI ReAct agent with AgentDeps, ModelRetry guardrails, self_evaluate, and evaluate_run
├── observe_agent.py     # Instrumented agent adding Logfire OpenTelemetry spans and warnings around guardrails, self-evaluation, and fallbacks
├── notes/               # Local directory created at runtime for saved .txt notes
├── .env.example         # Environment variable template for Google AI Studio API keys
└── README.md 
```

## What This Repo Demonstrates

* **Local MCP Server (`notes_server.py`):** Exposes filesystem tools over `stdio` using the MCP Python SDK (`mcp.server.mcpserver`), sanitizing filenames with `Path(filename).name` to prevent path traversal.
* **Typed Dependency Injection (`AgentDeps`):** Injects runtime configuration (`notes_dir`, `allowed_extensions`) and mutable audit state (`audit_log`, `last_written_file`) via `RunContext[AgentDeps]`.
* **Code-Enforced Guardrails (`ModelRetry`):** Validates file extensions in Python (`save_validated_note`) rather than relying on system prompt instructions, returning structured retry feedback when policy is violated.
* **In-Loop Reflection & Offline Grading:** Pairs an in-loop `self_evaluate` tool with a post-run `evaluate_run` harness that verifies trace steps, audit logs, and disk invariants across valid outcomes.
* **Wire-Level & Distributed Observability (`agent.py` & `observe_agent.py`):** 

    - `agent.py` prints every `ModelRequest` and `ModelResponse` turn via `format_trace`
    - Extends it in `observe_agent.py` with native Pydantic Logfire OpenTelemetry spans (`logfire.instrument_pydantic_ai()`) plus domain checkpoint warnings (`guardrail.save_validated_note`, `agent.self_evaluate`, `agent.attempt`).

## Quickstart

### 1. Prerequisites

* Python 3.11+
* A free-tier API key from [Google AI Studio](https://aistudio.google.com/)
_(optional, for cloud dashboard traces in `observe_agent.py`)_
* A free Personal account on [Pydantic Logfire](https://logfire.pydantic.dev/)

### 2. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pydantic-ai mcp python-dotenv logfire
```

### 3. Configure Your API Key

Create a `.env` file (or export directly in your shell). Ensure `GOOGLE_API_KEY` is unset if it holds an unrelated Google Cloud key, as `pydantic-ai` checks `GOOGLE_API_KEY` before `GEMINI_API_KEY`:

```bash
# Linux / macOS
unset GOOGLE_API_KEY
export GEMINI_API_KEY=your_gemini_api_key

# Windows cmd
set GOOGLE_API_KEY=
set GEMINI_API_KEY=your_gemini_api_key 
```

### 4. Run the Baseline Agent (`agent.py`)

```bash
python agent.py 
```

`agent.py` automatically spawns `notes_server.py` as a subprocess via `MCPToolset`, runs the ReAct loop, prints the validated `BriefOutput` JSON, outputs the step-by-step execution trace, and prints the `EvalReport`.

### 5. Run the Instrumented Agent (`observe_agent.py`)

`observe_agent.py` uses `logfire.configure(send_to_logfire="if-token-present")`, so it runs cleanly even without a Logfire project configured. To stream traces to the Logfire web UI:

```bash
logfire auth
logfire init
python observe_agent.py 
```

*(Note: `logfire auth` signs in your user session, while `logfire init` binds your local directory to a Logfire project by writing `.logfire/logfire_credentials.json`—or you can set `LOGFIRE_TOKEN` in your `.env` file.)*

## Free-Tier Model Notes & Rate Limits

* Each `RESPONSE` turn in the execution trace corresponds to **1 API request** toward your model's **RPM** (Requests Per Minute) and **RPD** (Requests Per Day) quotas. A 4-to-5-step ReAct run consumes 4–5 requests.
* To compare model behavior cleanly on policy rejection (e.g., requesting `today_focus.md` when only `.txt` is allowed), delete the `notes/` folder between runs so both models start from an empty directory.

## License 
MIT
 
