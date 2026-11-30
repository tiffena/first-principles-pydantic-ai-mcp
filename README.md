# pydantic-ai-mcp-first-principles

Companion code for **[Building Your First AI Agent and MCP Server from First Principles (with PydanticAI)]([https://tiffena.me](https://tiffena.me/blog/ai-infrastructure/first-principles-ai-agent-mcp-server-pydantic-ai/#inspecting-the-execution-trace))**. A minimal, two-file Python tutorial demonstrating how ReAct loops, local MCP `stdio` servers, typed dependencies, deterministic guardrails, and in-loop self-evaluation work on the wire without heavy framework abstractions.

## Repository Structure

```text
.
├── notes_server.py      # Local MCP server (v2.x) exposing list_notes, read_note, and write_note over stdio
├── first_agent.py       # PydanticAI ReAct agent with AgentDeps, ModelRetry guardrails, self_evaluate, and evaluate_run
├── notes/               # Local directory created at runtime for saved .txt notes
├── .env.example         # Environment variable template for Google AI Studio API keys
└── README.md
```
 
## What This Repo Demonstrates

* **Local MCP Server (`notes_server.py`):** Exposes filesystem tools over `stdio` using the MCP Python SDK (`mcp.server.mcpserver`), sanitizing filenames with `Path(filename).name` to prevent path traversal.
* **Typed Dependency Injection (`AgentDeps`):** Injects runtime configuration (`notes_dir`, `allowed_extensions`) and mutable audit state (`audit_log`, `last_written_file`) via `RunContext[AgentDeps]`.
* **Code-Enforced Guardrails (`ModelRetry`):** Validates file extensions in Python (`save_validated_note`) rather than relying on system prompt instructions, returning structured retry feedback when policy is violated.
* **In-Loop Reflection & Offline Grading:** Pairs an in-loop `self_evaluate` tool with a post-run `evaluate_run` harness that verifies trace steps, audit logs, and disk invariants across valid outcomes.
* **Wire-Level Observability (`format_trace`):** Prints every `ModelRequest` and `ModelResponse` turn with timestamps, tool arguments/returns, and token counts, plus model fallback across free-tier Gemini endpoints.

## Quickstart

### 1. Prerequisites

* Python 3.11+
* A free-tier API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pydantic-ai mcp python-dotenv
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

### 4. Run the Agent

```bash
python first_agent.py
```

`first_agent.py` automatically spawns `notes_server.py` as a subprocess via `MCPToolset`, runs the ReAct loop, prints the validated `BriefOutput` JSON, outputs the step-by-step execution trace, and prints the `EvalReport`.

## Free-Tier Model Notes & Rate Limits

* Each `RESPONSE` turn in the execution trace corresponds to **1 API request** toward your model's **RPM** (Requests Per Minute) and **RPD** (Requests Per Day) quotas. A 4-to-5-step ReAct run consumes 4–5 requests.
* To compare model behavior cleanly on policy rejection (e.g., requesting `today_focus.md` when only `.txt` is allowed), delete the `notes/` folder between runs so both models start from an empty directory.

## License

MIT

```

```
