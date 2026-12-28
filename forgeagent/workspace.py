"""Workspace-confined file and code exploration tools."""
from pathlib import Path
import re

class WorkspaceError(RuntimeError):
    pass

class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise WorkspaceError("A non-empty relative path is required.")
        candidate = (self.root / relative).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceError("Path escapes the configured workspace.") from exc
        return candidate

    def tree(self, path: str = ".", max_entries: int = 250) -> str:
        base = self.path(path)
        if not base.exists():
            raise WorkspaceError(f"Path does not exist: {path}")
        lines, count = [], 0
        ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".forgeagent", "bin", "obj", "build"}
        for item in sorted(base.rglob("*"), key=lambda p: str(p).lower()):
            if any(part in ignored for part in item.relative_to(base).parts):
                continue
            depth = len(item.relative_to(base).parts)
            lines.append("  " * (depth - 1) + ("[D] " if item.is_dir() else "[F] ") + item.name)
            count += 1
            if count >= max_entries:
                lines.append("... entry limit reached")
                break
        return "\n".join(lines) or "(empty workspace)"

    def read(self, path: str, max_chars: int = 30000) -> str:
        target = self.path(path)
        if not target.is_file():
            raise WorkspaceError(f"Not a file: {path}")
        data = target.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            return data[:max_chars] + f"\n...[truncated at {max_chars} characters]"
        return data

    def write(self, path: str, content: str) -> str:
        target = self.path(path)
        if not isinstance(content, str):
            raise WorkspaceError("File content must be text.")
        if len(content.encode("utf-8")) > 700_000:
            raise WorkspaceError("Refusing to write files larger than 700 KB in one operation.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return f"Wrote {path} ({len(content)} characters)."

    def replace(self, path: str, old: str, new: str) -> str:
        target = self.path(path)
        if not target.is_file():
            raise WorkspaceError(f"Not a file: {path}")
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            raise WorkspaceError(f"Expected the old text exactly once; found {count} matches. No change made.")
        target.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
        return f"Replaced one exact block in {path}."

    def search(self, pattern: str, path: str = ".", max_matches: int = 100) -> str:
        base = self.path(path)
        if not base.exists():
            raise WorkspaceError(f"Path does not exist: {path}")
        rx = re.compile(pattern, re.IGNORECASE)
        ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".forgeagent", "bin", "obj", "build"}
        results, count = [], 0
        candidates = [base] if base.is_file() else base.rglob("*")
        for file in candidates:
            if not file.is_file() or any(part in ignored for part in file.relative_to(self.root).parts):
                continue
            try:
                if file.stat().st_size > 1_000_000:
                    continue
                for number, line in enumerate(file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        results.append(f"{file.relative_to(self.root)}:{number}: {line[:300]}")
                        count += 1
                        if count >= max_matches:
                            return "\n".join(results) + "\n... match limit reached"
            except (OSError, UnicodeError):
                continue
        return "\n".join(results) or "No matches found."
