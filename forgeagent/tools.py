"""Validated workspace tools with an auditable action log."""
import subprocess
from pathlib import Path
from .workspace import Workspace, WorkspaceError

TOOL_HELP = """
Available tools:
- tree(path='.')
- read_file(path)
- verify_file(path, expected)  # exact UTF-8 content comparison
- write_file(path, content)
- replace_in_file(path, old, new)  # old text must match exactly once
- search_code(pattern, path='.')
- run(command, args=[])  # approval required; no shell, pipes or chaining
- git(command='status', args=[])  # read-only status/diff/log only
A tool call is not proof of task completion. Required file changes and successful
verification commands are checked independently by the orchestrator.
"""

class ToolError(RuntimeError):
    pass

class ToolRegistry:
    ALLOWED = {"cmake", "ctest", "ninja", "pytest", "python", "git"}
    GIT_READONLY = {"status", "diff", "log", "show", "branch"}

    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self.audit = []

    def _record(self, kind: str, **data):
        self.audit.append({"kind": kind, **data})

    def audit_mark(self) -> int:
        return len(self.audit)

    def events_since(self, mark: int) -> list[dict]:
        return self.audit[mark:]

    def describe(self, name: str, args: dict) -> str:
        if not isinstance(args, dict):
            raise ToolError("Tool arguments must be a JSON object.")
        if name == "tree":
            result = self.ws.tree(**args)
            self._record("inspect", tool=name, result=result[:1000])
            return result
        if name == "read_file":
            result = self.ws.read(**args)
            self._record("inspect", tool=name, path=args.get("path"), content=result[:30000])
            return result
        if name == "verify_file":
            path = args.get("path")
            expected = args.get("expected")
            if not isinstance(path, str) or not isinstance(expected, str):
                raise ToolError("verify_file requires string arguments: path and expected.")
            actual = self.ws.read(path, max_chars=700_000)
            matched = actual == expected
            self._record("inspect", tool=name, path=path, content=actual[:30000])
            self._record("file_verify_success" if matched else "file_verify_failure",
                         tool=name, path=path, expected=expected, actual=actual[:30000])
            if not matched:
                return f"CONTENT MISMATCH for {path}. Expected {len(expected)} characters; found {len(actual)}."
            return f"VERIFIED: {path} exactly matches the expected UTF-8 text ({len(actual)} characters)."
        if name == "search_code":
            result = self.ws.search(**args)
            self._record("inspect", tool=name, path=args.get("path", "."))
            return result
        if name == "write_file":
            result = self.ws.write(**args)
            self._record("write", tool=name, path=args.get("path"))
            return result
        if name == "replace_in_file":
            result = self.ws.replace(**args)
            self._record("write", tool=name, path=args.get("path"))
            return result
        if name in {"run", "git"}:
            command = "git" if name == "git" else args.get("command", "")
            argv = args.get("args", [])
            if command not in self.ALLOWED:
                raise ToolError(f"Command is not allowed: {command}")
            if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
                raise ToolError("args must be a list of strings")
            if len(argv) > 60:
                raise ToolError("Too many command arguments")
            if command == "git" and (not argv or argv[0] not in self.GIT_READONLY):
                raise ToolError("Only read-only git status/diff/log/show/branch commands are allowed")
            if any(x in {"|", "||", "&&", ";", ">", "<", "&"} for x in argv):
                raise ToolError("Shell operators are not permitted")
            if command == "python":
                if argv[:1] != ["-m"] or len(argv) < 2 or argv[1] not in {"pytest", "unittest", "compileall"}:
                    raise ToolError("Only python -m pytest, unittest or compileall is allowed")
            return "APPROVAL_REQUIRED"
        raise ToolError(f"Unknown tool: {name}")

    def execute_command(self, name: str, args: dict) -> str:
        command = "git" if name == "git" else args["command"]
        argv = args.get("args", [])
        try:
            proc = subprocess.run(
                [command, *argv], cwd=self.ws.root, text=True,
                capture_output=True, timeout=300, shell=False
            )
        except FileNotFoundError:
            result = f"Executable not found: {command}"
            self._record("command_failure", command=command, args=argv, exit_code=None, output=result)
            return result
        except subprocess.TimeoutExpired:
            result = "Command timed out after 300 seconds."
            self._record("command_failure", command=command, args=argv, exit_code=None, output=result)
            return result
        output = (proc.stdout + "\n" + proc.stderr).strip()
        result = f"Exit code: {proc.returncode}\n{output[-18000:]}"
        if proc.returncode != 0:
            kind = "command_failure"
        else:
            is_verification = (
                command in {"pytest", "ctest"}
                or (command == "python" and len(argv) >= 2 and argv[0] == "-m"
                    and argv[1] in {"pytest", "unittest", "compileall"})
                or (command == "cmake" and "--build" in argv)
                or (command == "ninja")
            )
            kind = "verification_success" if is_verification else "command_success"
        self._record(kind, command=command, args=argv, exit_code=proc.returncode, output=output[-18000:])
        return result
