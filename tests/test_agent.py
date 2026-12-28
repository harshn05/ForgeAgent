import contextlib
import io
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from forgeagent.agent import Agent
from forgeagent.memory import Memory
from forgeagent.tools import ToolRegistry, ToolError
from forgeagent.workspace import Workspace

class FakeLLM:
    def __init__(self):
        self.responses = [
            {"goal": "Inspect workspace", "steps": [{"id": "s1", "task": "Inspect files", "done_when": "Workspace tree has been inspected"}], "verification": []},
            {"tool": "tree", "arguments": {"path": "."}, "reason": "Discover repository structure"},
            {"step_complete": True, "summary": "Inspected workspace tree"},
            {"final": "Workspace inspected. No files changed."},
        ]
    def chat_json(self, messages):
        return self.responses.pop(0)

class AgentTests(unittest.TestCase):
    def test_plan_execute_report_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.py").write_text("answer = 42\n", encoding="utf-8")
            memory = Memory(root)
            fake_llm = FakeLLM()
            agent = Agent(fake_llm, ToolRegistry(Workspace(root)), memory, max_steps=10)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                agent.run("Inspect this workspace")
            self.assertIn("FORGEAGENT VERIFIED STATUS", output.getvalue())
            self.assertEqual(fake_llm.responses, [])
            self.assertEqual(memory.recent()[0]["status"], "verified")


    def test_completion_requires_real_file_change_and_verification(self):
        events = [{"kind": "inspect", "tool": "tree"}]
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(None, ToolRegistry(Workspace(Path(tmp))), None)
            problems = agent._task_requirements("Implement feature and run tests", events)
        self.assertTrue(any("file creation or modification" in p for p in problems))
        self.assertTrue(any("verification command" in p for p in problems))

    def test_completion_accepts_recorded_write_and_successful_test(self):
        events = [
            {"kind": "write", "tool": "write_file", "path": "src/main.py"},
            {"kind": "verification_success", "command": "python",
             "args": ["-m", "pytest"], "exit_code": 0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tools = ToolRegistry(Workspace(Path(tmp)))
            tools.ws.write("src/main.py", "print('ok')\\n")
            agent = Agent(None, tools, None)
            self.assertEqual(agent._task_requirements("Implement feature and run tests", events), [])

    def test_step_completion_requires_tool_evidence(self):
        self.assertIsNotNone(Agent._step_evidence_error("Inspect source files", []))
        self.assertIsNone(Agent._step_evidence_error(
            "Inspect source files", [{"kind": "inspect", "tool": "tree"}]))


    def test_implementation_task_is_verified_only_with_write_and_test_exit_zero(self):
        class FlowLLM:
            def __init__(self):
                self.responses = [
                    {"goal": "Create and test a tiny module", "steps": [
                        {"id": "1", "task": "Create the module file", "done_when": "The module exists"},
                        {"id": "2", "task": "Run tests", "done_when": "The test command exits zero"},
                    ], "verification": ["File exists", "Tests exit zero"]},
                    {"tool": "write_file", "arguments": {"path": "src/app.py", "content": "answer = 42\n"}, "reason": "Create requested source"},
                    {"step_complete": True, "summary": "Created src/app.py"},
                    {"tool": "run", "arguments": {"command": "python", "args": ["-m", "pytest", "-q"]}, "reason": "Run verification"},
                    {"step_complete": True, "summary": "Test command returned exit code zero"},
                    {"final": "The module was created and tests passed."},
                ]
            def chat_json(self, messages):
                return self.responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = Memory(root)
            tools = ToolRegistry(Workspace(root))
            def fake_execute(name, args):
                tools._record("verification_success", command="python",
                              args=["-m", "pytest", "-q"], exit_code=0, output="2 passed")
                return "Exit code: 0\n2 passed"
            tools.execute_command = fake_execute
            agent = Agent(FlowLLM(), tools, memory, max_steps=12)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), mock.patch("builtins.input", return_value="y"):
                agent.run("Create a Python module and run tests")
            self.assertEqual(memory.recent()[0]["status"], "verified")
            self.assertTrue((root / "src" / "app.py").is_file())
            self.assertIn("Status: verified", output.getvalue())

    def test_command_requires_approval_and_rejects_shell_ops(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = ToolRegistry(Workspace(Path(tmp)))
            self.assertEqual(tools.describe("run", {"command": "cmake", "args": ["--version"]}), "APPROVAL_REQUIRED")
            with self.assertRaises(ToolError):
                tools.describe("run", {"command": "cmake", "args": ["--version", "&&", "whoami"]})


    def test_inspection_step_cannot_write_files(self):
        class ScopeLLM:
            def __init__(self):
                self.responses = [
                    {"goal": "Inspect workspace", "steps": [
                        {"id": "1", "task": "Inspect the workspace", "done_when": "The workspace tree is inspected"}
                    ], "verification": []},
                    {"tool": "write_file", "arguments": {"path": "should-not-exist.txt", "content": "bad"}, "reason": "Try to create a file early"},
                    {"tool": "tree", "arguments": {"path": "."}, "reason": "Inspect workspace"},
                    {"step_complete": True, "summary": "Workspace tree inspected"},
                    {"final": "Inspection completed."},
                ]
            def chat_json(self, messages):
                return self.responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = Memory(root)
            agent = Agent(ScopeLLM(), ToolRegistry(Workspace(root)), memory, max_steps=12)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                agent.run("Inspect workspace")
            self.assertFalse((root / "should-not-exist.txt").exists())
            self.assertEqual(memory.recent()[0]["status"], "verified")
            self.assertIn("Scope guard", output.getvalue())

    def test_process_command_budget_stops_model_command_loop(self):
        class CommandLoopLLM:
            def __init__(self):
                self.responses = [
                    {"goal": "Run tests", "steps": [
                        {"id": "1", "task": "Run tests", "done_when": "A test command exits zero"}
                    ], "verification": ["Test command exits zero"]},
                    {"tool": "run", "arguments": {"command": "python", "args": ["-m", "pytest", "-q"]}, "reason": "Run tests"},
                    {"tool": "run", "arguments": {"command": "python", "args": ["-m", "pytest", "-v"]}, "reason": "Try another test invocation"},
                    {"tool": "run", "arguments": {"command": "python", "args": ["-m", "pytest", "--maxfail=1"]}, "reason": "Keep retrying tests"},
                    {"final": "Tests were run."},
                ]
            def chat_json(self, messages):
                return self.responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = Memory(root)
            tools = ToolRegistry(Workspace(root))
            calls = []
            def fake_execute(name, args):
                calls.append((name, args))
                tools._record("verification_success", command="python", args=args["args"],
                              exit_code=0, output="2 passed")
                return "Exit code: 0\\n2 passed"
            tools.execute_command = fake_execute
            agent = Agent(CommandLoopLLM(), tools, memory, max_steps=12)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), mock.patch("builtins.input", return_value="y"):
                agent.run("Run tests")
            self.assertEqual(len(calls), 2)
            self.assertEqual(memory.recent()[0]["status"], "verified")
            self.assertIn("Per-step command budget reached", output.getvalue())


    def test_smoke_task_creates_reads_and_verifies_file_without_shell_command(self):
        expected = "ForgeAgent is operational"
        class SmokeLLM:
            def __init__(self):
                self.responses = [
                    {"goal": "Create, write, read back and verify a smoke-test file", "steps": [
                        {"id": "1", "task": "Inspect the workspace", "done_when": "Workspace tree inspected"},
                        {"id": "2", "task": "Create the smoke test file", "done_when": "The file exists"},
                        {"id": "3", "task": "Write the expected text", "done_when": "The expected text is written"},
                        {"id": "4", "task": "Read the file back and verify exact contents", "done_when": "Read content matches expected text"},
                        {"id": "5", "task": "Report the actual file path", "done_when": "Actual workspace path is identified"},
                        {"id": "6", "task": "Report the verification result", "done_when": "Result is based on read-back evidence"},
                    ], "verification": ["File exists", "Exact contents match"]},
                    {"tool": "tree", "arguments": {"path": "."}, "reason": "Inspect workspace"},
                    {"step_complete": True, "summary": "Workspace inspected"},
                    {"tool": "write_file", "arguments": {"path": "agent-smoke-test.txt", "content": ""}, "reason": "Create file"},
                    {"step_complete": True, "summary": "File created"},
                    {"tool": "write_file", "arguments": {"path": "agent-smoke-test.txt", "content": expected}, "reason": "Write expected text"},
                    {"step_complete": True, "summary": "Expected text written"},
                    {"tool": "verify_file", "arguments": {"path": "agent-smoke-test.txt", "expected": expected}, "reason": "Read back and compare exact contents"},
                    {"step_complete": True, "summary": "Deterministic read-back matched the expected text"},
                    {"final": "The file was created and its exact content was verified."},
                ]
            def chat_json(self, messages):
                return self.responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = Memory(root)
            agent = Agent(SmokeLLM(), ToolRegistry(Workspace(root)), memory, max_steps=24)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                agent.run("Create agent-smoke-test.txt, write the expected text, read it back and verify exact contents, then report its path and result.")
            target = root / "agent-smoke-test.txt"
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_text(encoding="utf-8"), expected)
            self.assertEqual(memory.recent()[0]["status"], "verified")
            self.assertIn("Status: verified", output.getvalue())
            self.assertIn(str(target), output.getvalue())
            self.assertIn("Reporting step satisfied from orchestrator evidence", output.getvalue())

    def test_verify_file_records_mismatch_without_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = ToolRegistry(Workspace(root))
            tools.ws.write("sample.txt", "actual")
            result = tools.describe("verify_file", {"path": "sample.txt", "expected": "expected"})
            self.assertIn("CONTENT MISMATCH", result)
            events = tools.events_since(0)
            self.assertTrue(any(e.get("kind") == "file_verify_failure" for e in events))
            self.assertFalse(any(e.get("kind") == "file_verify_success" for e in events))

    def test_reporting_steps_are_orchestrator_only_and_never_call_tools(self):
        class ReportingLLM:
            def __init__(self):
                self.calls = 0
                self.responses = [
                    {"goal": "Create and verify a file, then report its path and result", "steps": [
                        {"id": "1", "task": "Inspect the workspace", "done_when": "Workspace inspected"},
                        {"id": "2", "task": "Create the file", "done_when": "File created"},
                        {"id": "3", "task": "Verify exact file contents", "done_when": "Exact text matches"},
                        {"id": "4", "task": "Report the actual file path", "done_when": "Path is reported"},
                        {"id": "5", "task": "Report the verification result", "done_when": "Result is reported"},
                    ], "verification": ["File exists", "Exact contents match"]},
                    {"tool": "tree", "arguments": {"path": "."}, "reason": "Inspect workspace"},
                    {"step_complete": True, "summary": "Workspace inspected"},
                    {"tool": "write_file", "arguments": {"path": "smoke.txt", "content": "hello"}, "reason": "Create and write file"},
                    {"step_complete": True, "summary": "File written"},
                    {"tool": "verify_file", "arguments": {"path": "smoke.txt", "expected": "hello"}, "reason": "Compare exact contents"},
                    {"step_complete": True, "summary": "Exact contents verified"},
                    {"final": "File created and verified."},
                ]
            def chat_json(self, messages):
                self.calls += 1
                return self.responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = Memory(root)
            llm = ReportingLLM()
            tools = ToolRegistry(Workspace(root))
            agent = Agent(llm, tools, memory, max_steps=20)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                agent.run("Create smoke.txt, write hello, verify exact contents, then report its path and verification result.")
            self.assertEqual(memory.recent()[0]["status"], "verified")
            self.assertEqual(llm.calls, 8)  # plan + 3 action/completion pairs + final; reports made no LLM calls
            self.assertEqual(llm.responses, [])
            self.assertIn(str(root / "smoke.txt"), output.getvalue())
            self.assertIn("Action turns used: 6/20", output.getvalue())
            self.assertNotIn("Action 7", output.getvalue())

if __name__ == "__main__": unittest.main()
