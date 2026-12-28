import argparse
from pathlib import Path
from .agent import Agent
from .config import Config
from .llm import OllamaClient, LLMError
from .memory import Memory
from .tools import ToolRegistry
from .workspace import Workspace

BANNER = r"""
  _____ ____  ____   ____ _____   _    ____ _____ _   _ _____
 |  ___/ ___||  _ \ / ___| ____| / \  / ___| ____| \ | |_   _|
 | |_  \___ \| |_) | |  _|  _|  / _ \| |  _|  _| |  \| | | |
 |  _|  ___) |  __/| |_| | |___/ ___ \ |_| | |___| |\  | | |
 |_|   |____/|_|    \____|_____/_/   \_\____|_____|_| \_| |_|
"""

def read_task_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Task file is empty.")
    return text

def main():
    parser = argparse.ArgumentParser(description="ForgeAgent autonomous software engineer")
    parser.add_argument("--workspace", default=".", help="Repository/workspace to work in")
    parser.add_argument("--model", default=None, help="Ollama model name")
    parser.add_argument("--task-file", help="Read a long task from a UTF-8 text/Markdown file")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    cfg = Config()
    root = Path(args.workspace).resolve()
    workspace = Workspace(root)
    memory = Memory(root)
    llm = OllamaClient(args.model or cfg.model, cfg.ollama_host, cfg.request_timeout)
    agent = Agent(llm, ToolRegistry(workspace), memory, args.max_steps or cfg.max_steps, cfg.max_context_chars)
    print(BANNER)
    print(f"ForgeAgent | model={args.model or cfg.model}")
    print(f"Workspace: {root}")
    print("File edits are workspace-confined. Every process command requires approval.")
    print("Commands: /task (multiline), /history, /help, /quit")
    if args.task_file:
        try:
            agent.run(read_task_file(Path(args.task_file)))
        except (OSError, ValueError, LLMError, RuntimeError) as exc:
            print(f"[Error] {exc}")
        return
    while True:
        try:
            task = input("\nforge> ").strip()
            if task.lower() in {"/quit", "/exit", "quit", "exit"}:
                break
            if task == "/help":
                print("Enter a one-line task, or use /task then enter multiple lines and finish with /end.\nUse --task-file task.md for long specifications.")
                continue
            if task == "/history":
                for item in memory.recent(): print(f"#{item['id']} [{item['status']}] {item['goal']}")
                continue
            if task == "/task":
                print("Enter task details. Finish with a line containing /end:")
                lines = []
                while True:
                    line = input("... ")
                    if line.strip() == "/end": break
                    lines.append(line)
                task = "\n".join(lines).strip()
            if not task:
                continue
            agent.run(task)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting ForgeAgent.")
            break
        except (LLMError, RuntimeError, ValueError) as exc:
            print(f"\n[Error] {exc}")

if __name__ == "__main__":
    main()
