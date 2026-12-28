# ForgeAgent

ForgeAgent is a local-first autonomous software engineering agent powered by Ollama. It is designed for repository-level tasks: inspect code, plan work, edit files, build/test, diagnose failures, and report evidence.

## Requirements
- Python 3.12+
- Ollama running locally
- `qwen2.5-coder:7b` (or another model available in Ollama)

## Start

```cmd
ollama list
ollama run qwen2.5-coder:7b "Return the word ready"
```

From the extracted ForgeAgent folder:

```cmd
C:\Path\To\WinPython\python\python.exe -m forgeagent --model qwen2.5-coder:7b --workspace C:\path\to\your\repo
```

Use a disposable copy or a clean Git branch first. ForgeAgent writes files inside the selected workspace. It does not commit, push, merge, install packages, or execute shell commands. Every build/test/process command requires interactive approval.

## Long tasks

Recommended: put the task in a UTF-8 Markdown file and launch:

```cmd
C:\Path\To\WinPython\python\python.exe -m forgeagent --workspace C:\path\to\repo --task-file task.md
```

Or launch interactively and enter `/task`, paste multiple lines, then enter `/end` on its own line.

## Commands
- `/task`: multiline task entry
- `/history`: show recent task records
- `/help`: usage help
- `/quit`: exit

## Architecture
1. **Planner** creates a bounded, ordered plan with completion criteria.
2. **Execution loop** asks the model for one tool action at a time.
3. **Tool registry** validates paths and commands; commands run without a shell and require approval.
4. **Observer** feeds exact tool output back to the model.
5. **Loop guard** blocks repeated identical actions immediately, limits process commands to two per step, and stops a step instead of allowing retry loops.
6. **Step scope guard** prevents file writes during inspection-only steps and prevents process commands outside test/build steps.
7. **Memory** persists plans, actions, checkpoints and reports in `.forgeagent/memory.sqlite3`.
8. **Evidence gate** rejects step completion without tool activity; implementation steps require a successful file write, and test/build steps require a successful verification command with exit code 0.
9. **Authoritative status** is computed by the orchestrator, not copied from the model. The final status is `verified` only when all plan steps and task-level evidence checks pass; otherwise it is `incomplete_unverified`.
10. **File verification** checks that recorded changed files still exist and are non-empty.
11. **Exact-content verification** uses the workspace-confined `verify_file(path, expected)` tool and compares UTF-8 contents deterministically.
12. **Reporting-only steps** are completed by the orchestrator from recorded evidence; they do not invoke the LLM or consume tool/action budget.
13. **No shell for reporting**: path reporting and verification summaries are derived from actual workspace paths and audit events.
14. **Task-scoped audit** ensures evidence from an earlier run cannot satisfy the current task.
15. **Bounded execution** defaults to 24 total model/action turns, with a maximum of 8 turns per step and a hard cap of 40 even if configured higher.

## Tools
- Workspace tree and code search
- Read/write files
- Exact UTF-8 file-content verification
- Exact single-occurrence file replacement
- Approved CMake, CTest, Ninja, pytest, Python test/compile and read-only Git commands

## Safety notes
This is an early engineering agent, not a secure sandbox against hostile code. Approved build/test commands can execute project-defined build scripts. Review each command before approval. Use a disposable checkout, keep backups, and inspect `git diff` before accepting changes. Never point it at a valuable working tree without a clean commit or backup.

## Tests
Run the built-in tests without installing pytest:

```cmd
python -m unittest discover -s tests -v
```

## Current limitations
- Planning and tool selection depend on the local model's instruction-following quality.
- No native tool-calling dependency; JSON mode is used for broad Ollama compatibility.
- No automatic patch application from unified diffs yet.
- No automatic Git commits or pull-request creation.
- C++ semantic analysis is currently delegated to the model and compiler/toolchain.
- Evidence gates are intentionally conservative: tasks whose wording requests edits/tests must produce corresponding audited writes and successful verification commands.
