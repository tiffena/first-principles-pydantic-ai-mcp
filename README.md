# Building, Instrumenting, and Evaluating a First-Principles AI Agent (with PydanticAI, MCP, and Logfire)

Companion code for [Building Your First AI Agent and MCP Server from First Principles (with PydanticAI)](https://tiffena.me/blog/ai-infrastructure/first-principles-ai-agent-mcp-server-pydantic-ai/), its [observability sequel](https://tiffena.me/blog/ai-infrastructure/instrumenting-first-principles-agent-logfire-mlflow-langfuse-langsmith/), and the [evaluation sequel](https://tiffena.me/blog/ai-infrastructure/evaluating-first-principles-ai-agent-pydantic-evals-logfire/). A minimal Python tutorial demonstrating how ReAct loops, local MCP `stdio` servers, typed dependencies, deterministic guardrails, in-loop self-evaluation, OpenTelemetry observability, and `pydantic-evals` trajectory benchmarking work on the wire without heavy framework abstractions.

## Repository Structure

```text
.
├── notes_server.py      # Local MCP server (v2.x) exposing list_notes, read_note, and write_note over stdio
├── agent.py             # Baseline PydanticAI ReAct agent with AgentDeps, ModelRetry guardrails, self_evaluate, and evaluate_run
├── observe_agent.py     # Instrumented agent adding Logfire OpenTelemetry spans and warnings around guardrails, self-evaluation, and fallbacks
├── eval_agent.py        # Multi-provider evaluation harness adding pydantic-evals Datasets, isolated per-case state, and trajectory grading
├── notes/               # Local directory created at runtime for saved .txt notes in single-run mode
├── .eval_runs/          # Isolated per-case directories created at runtime during --eval suite runs
├── .env.example         # Environment variable template for Google AI Studio, Groq, and Logfire keys
└── README.md
````

## What This Repo Demonstrates

- **Local MCP Server (`notes_server.py`):** Exposes filesystem tools over `stdio` using the MCP Python SDK (`mcp.server.mcpserver`), sanitizing filenames with `Path(filename).name` to prevent path traversal.
    
- **Typed Dependency Injection (`AgentDeps`):** Injects runtime configuration (`notes_dir`, `allowed_extensions`) and mutable audit state (`audit_log`, `last_written_file`) via `RunContext[AgentDeps]`.
    
- **Code-Enforced Guardrails (`ModelRetry`):** Validates file extensions in Python (`save_validated_note`) rather than relying on system prompt instructions, returning non-interactive retry feedback when policy is violated.
    
- **In-Loop Reflection & Offline Grading:** Pairs an in-loop `self_evaluate` tool with a post-run `evaluate_run` harness that verifies trace steps, audit logs, and disk invariants across valid outcomes.
    
- **Wire-Level & Distributed Observability (`agent.py` & `observe_agent.py`):**
    
    - `agent.py` prints every `ModelRequest` and `ModelResponse` turn via `format_trace`. 
    - `observe_agent.py` adds native Pydantic Logfire OpenTelemetry spans (`logfire.instrument_pydantic_ai()`) plus domain checkpoint warnings (`guardrail.save_validated_note`, `agent.self_evaluate`, `agent.attempt`).
        
- **Trajectory & Outcome Evaluation (`eval_agent.py`):** Wraps 4 isolated test `Case`s in a `pydantic-evals` `Dataset` (`FirstAgentTrajectoryEvaluator`), shares a single `MCPToolset` session across the suite, supports both Google Gemini and Groq models, and streams experiment comparisons directly to Logfire.
    

## Quickstart

### 1. Prerequisites

- Python 3.11+ 
- A free-tier API key from [Google AI Studio](https://aistudio.google.com/?authuser=1) 
- _(Optional, for multi-provider evals in `eval_agent.py`)_ A free-tier API key from [Groq Console 
- _(Optional, for cloud dashboard traces and Evals comparisons)_ A free Personal account on [Pydantic Logfire](https://logfire.pydantic.dev/)
    

### 2. Install Dependencies

 
```Bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pydantic-ai "pydantic-ai[groq]" pydantic-evals mcp python-dotenv logfire
```

### 3. Configure Your Environment Variables

Set persistent user/shell environment variables (or add them to `.env`). Ensure `GOOGLE_API_KEY` is unset if it holds an unrelated Google Cloud key, as `pydantic-ai` checks `GOOGLE_API_KEY` before `GEMINI_API_KEY`: 
 

```Bash
# Linux / macOS
unset GOOGLE_API_KEY
export GEMINI_API_KEY=your_gemini_api_key
export GROQ_API_KEY=your_groq_api_key
export LOGFIRE_TOKEN=your_logfire_write_token

# Windows (cmd)
set GOOGLE_API_KEY=
set GEMINI_API_KEY=your_gemini_api_key
set GROQ_API_KEY=your_groq_api_key
set LOGFIRE_TOKEN=your_logfire_write_token
```

### 4. Run the Baseline Agent (`agent.py`)

 

```Bash
python agent.py
```

`agent.py` automatically spawns `notes_server.py` as a subprocess via `MCPToolset`, runs the ReAct loop, prints the validated `BriefOutput` JSON, outputs the step-by-step execution trace, and prints the `EvalReport`. 

### 5. Run the Instrumented Agent (`observe_agent.py`)

`observe_agent.py` uses `logfire.configure(send_to_logfire="if-token-present")`, so it runs cleanly even without a Logfire project configured. To stream traces to the Logfire web UI: 


```Bash
logfire auth
logfire init
python observe_agent.py
```

_(Note: `logfire auth` signs in your user session, while `logfire init` binds your local directory to a Logfire project by writing `.logfire/logfire_credentials.json`—or you can set `LOGFIRE_TOKEN` directly in your environment.) 

### 6. Run the Evaluation Suite (`eval_agent.py`)

`eval_agent.py` supports both single-run pilot mode and the 4-case `pydantic-evals` suite (`--eval`), running cases sequentially (`max_concurrency=1`) with an explicit `--pause` delay to stay under free-tier token-per-minute (TPM) ceilings: 


```Bash
# Run the 4-case eval suite against Google Gemini
python eval_agent.py --eval --provider google --model gemini-3.5-flash-lite --pause 15

# Run the 4-case eval suite against Groq
python eval_agent.py --eval --provider groq --model openai/gpt-oss-120b --pause 15

# Run single-prompt pilot mode (without --eval)
python eval_agent.py --provider google --model gemini-3.5-flash-lite
```

## Free-Tier Model Notes & Rate Limits

- Each `RESPONSE` turn in the execution trace corresponds to **1 API request** toward your model's **RPM** (Requests Per Minute) and **RPD** (Requests Per Day) quotas. A 4-to-5-step ReAct run consumes 4–5 requests.
    
- Reasoning models (such as `openai/gpt-oss-120b` on Groq) emit hidden reasoning tokens alongside growing multi-turn conversation history, making **TPM** (Tokens Per Minute, e.g., 8,000 TPM on Groq's free tier) the primary bottleneck during back-to-back eval cases. Use `--pause 15` when running `--eval` against tight TPM limits.
    
- In single-run mode (`agent.py`, `observe_agent.py`, or `eval_agent.py` without `--eval`), delete the `notes/` folder between runs so models start from an empty directory. In `--eval` mode, `eval_agent.py` isolates each case inside `.eval_runs/case_N` automatically.

## License

MIT 
