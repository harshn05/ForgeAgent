"""Evidence-gated plan/execute/verify agent loop."""
import json
import hashlib
import re
from .llm import LLMError
from .tools import TOOL_HELP, ToolError
from .workspace import WorkspaceError

PLANNER_PROMPT = """You are the planning component of ForgeAgent, a careful software engineer.
Create a practical, ordered plan for the user's task.
Return ONLY JSON: {"goal":string,"steps":[{"id":string,"task":string,"done_when":string}],"verification":[string]}
Use 3-8 concrete steps, never more than 8. Every step must have non-empty id, task and done_when.
The configured workspace already contains the project. NEVER propose cloning/downloading unless explicitly requested.
Start by inspecting the existing workspace and relevant source/tests. For implementation tasks, include actual file edits.
For testing tasks, include running the real test/build command and inspecting its exit code/output.
Do not invent repository facts. Work only inside the configured workspace. Keep steps small for a 7B coding model."""

ENGINEER_PROMPT = """You are ForgeAgent, an autonomous software engineering agent.
Work only inside the configured workspace. Inspect relevant files before editing. Make focused changes.
Use tools to perform every action. A statement that work was done is NOT evidence.
For file creation/modification, call write_file or replace_in_file. For exact file-content checks, call verify_file(path, expected); do not use shell commands for this. For tests/builds, run the actual command and inspect its exit code.
Never claim a test passed unless a tool returned exit code 0. Never use git commit, push, merge, install packages,
network access, shell syntax, or commands outside the tool policy.
Respond with exactly one JSON object:
{"tool":"tool_name","arguments":{...},"reason":"brief explanation"}
or {"step_complete":true,"summary":"what was accomplished and evidence"}
or {"final":"final report"}
""" + TOOL_HELP + """
Do not mark a step complete until its required evidence exists. If blocked, explain the blocker.
Reporting-only steps (report, summarize, state, provide, display) require no tool call; the orchestrator handles them from collected evidence.
Do not use run/git to report a path, summarize results, or perform a simple file-content check.
Do not repeat identical failed actions. Do not invent file paths or test results."""

_WRITE_RE = re.compile(r"\b(implement|create|write|modify|update|fix|add|refactor|repair|generate|change|edit|remove|delete)\b", re.I)
# Only commands that genuinely imply a build/test process. Plain-language file
# verification (for example, "read the file back and verify its contents") is
# satisfied by read_file evidence, not by launching pytest.
_TEST_RE = re.compile(r"\b(pytest|unittest|ctest|benchmark)\b|\b(run|execute|rerun|perform|launch)\s+(?:the\s+)?(?:complete\s+)?tests?\b|\btest suite\b|\b(build|compile)\b", re.I)
_INSPECT_RE = re.compile(r"\b(inspect|review|read|analy[sz]e|explore|identify|audit|discover)\b", re.I)
_VERIFY_RE = re.compile(r"\b(verify|verification|validate|confirm|check)\b", re.I)
_FILE_VERIFY_RE = re.compile(
    r"\b(?:verify|verification|validate|confirm|check)\b.*\b(?:file|contents?|text|read.?back|exact)\b|"
    r"\b(?:file|contents?|text)\b.*\b(?:verify|verification|validate|confirm|check)\b",
    re.I,
)
_REPORT_ONLY_RE = re.compile(
    r"^\s*(?:report|summari[sz]e|state|display|present)\b|"
    r"^\s*provide\s+(?:(?:the|a|an)\s+)?(?:actual|absolute|file|verification|final|task|result|status|summary|findings|output)\b",
    re.I,
)

class Agent:
    def __init__(self, llm, tools, memory, max_steps=24, max_context_chars=24000):
        self.llm, self.tools, self.memory = llm, tools, memory
        # max_steps is a hard cap on model/action turns for the entire task.
        self.max_steps = max(1, min(int(max_steps), 40))
        self.max_context_chars = max_context_chars

    def _messages(self, system, history):
        total, kept = 0, []
        for item in reversed(history):
            size = len(item.get("content", ""))
            if kept and total + size > self.max_context_chars:
                break
            kept.append(item)
            total += size
        return [{"role": "system", "content": system}] + list(reversed(kept))

    def _ask(self, system, history):
        try:
            return self.llm.chat_json(self._messages(system, history))
        except LLMError as exc:
            history.append({"role": "user", "content": f"Previous response could not be processed: {exc}. Return one valid JSON object matching the schema."})
            return self.llm.chat_json(self._messages(system, history))

    @staticmethod
    def _valid_plan(candidate):
        steps = candidate.get("steps") if isinstance(candidate, dict) else None
        return (
            isinstance(steps, list) and 1 <= len(steps) <= 8
            and all(isinstance(s, dict)
                    and isinstance(s.get("id"), str) and bool(s["id"].strip())
                    and isinstance(s.get("task"), str) and bool(s["task"].strip())
                    and isinstance(s.get("done_when"), str) and bool(s["done_when"].strip())
                    for s in steps)
        )

    @staticmethod
    def _step_evidence_error(task: str, events: list[dict]) -> str | None:
        if not events:
            return "No tool was executed in this step. A model-generated summary is not evidence."
        kinds = {e.get("kind") for e in events}
        if _INSPECT_RE.search(task) and "inspect" not in kinds:
            return "This step requires workspace/file inspection, but no successful inspection/read action was recorded."
        if _WRITE_RE.search(task) and "write" not in kinds:
            # Inspection/planning language alone does not require a write.
            if not _INSPECT_RE.search(task):
                return "This step requires a file change, but no successful write_file/replace_in_file action was recorded."
        if _FILE_VERIFY_RE.search(task) and not _TEST_RE.search(task):
            if not any(e.get("kind") == "file_verify_success" for e in events):
                return "This step requires an exact file-content check. Use verify_file(path, expected); a model claim or plain read is insufficient."
        if _TEST_RE.search(task):
            successful = [e for e in events if e.get("kind") == "verification_success"]
            if not successful:
                return "This step requires build/test verification, but no approved command returned exit code 0."
        return None

    def _task_requirements(self, goal: str, events: list[dict]) -> list[str]:
        problems = []
        if _WRITE_RE.search(goal):
            if not any(e.get("kind") == "write" for e in events):
                problems.append("No successful workspace file creation or modification was recorded.")
        if _TEST_RE.search(goal):
            successful = [e for e in events if e.get("kind") == "verification_success"]
            if not successful:
                problems.append("No approved test/build/verification command returned exit code 0.")
        if _FILE_VERIFY_RE.search(goal) and not _TEST_RE.search(goal):
            verified_files = [e for e in events if e.get("kind") == "file_verify_success"]
            if not verified_files:
                problems.append("No deterministic verify_file check confirmed the requested exact file contents.")
            for event in verified_files:
                try:
                    actual = self.tools.ws.read(event["path"], max_chars=700_000)
                    if actual != event.get("expected"):
                        problems.append(f"File contents changed after verification: {event['path']}")
                except Exception:
                    problems.append(f"Verified file is no longer readable: {event.get('path')}")

        for event in events:
            if event.get("kind") == "write":
                rel = event.get("path")
                try:
                    target = self.tools.ws.path(rel)
                    if not target.is_file() or target.stat().st_size == 0:
                        problems.append(f"Recorded file change is missing or empty: {rel}")
                except Exception:
                    problems.append(f"Recorded file change cannot be verified: {rel}")
        return problems

    @staticmethod
    def _step_tool_policy(task: str, tool_name: str) -> bool:
        """Keep the model inside the current plan step instead of doing future work early."""
        is_inspection = bool(_INSPECT_RE.search(task))
        is_write = bool(_WRITE_RE.search(task))
        is_test = bool(_TEST_RE.search(task))
        if tool_name in {"tree", "read_file", "search_code"}:
            return True
        if tool_name == "verify_file":
            return bool(_FILE_VERIFY_RE.search(task))
        if tool_name in {"write_file", "replace_in_file"}:
            return is_write
        if tool_name in {"run", "git"}:
            return is_test
        return False

    def run(self, goal: str):
        print("\n[ForgeAgent] Planning task...")
        task_audit_mark = self.tools.audit_mark()
        planner_history = [{"role": "user", "content": goal}]
        plan_obj = self._ask(PLANNER_PROMPT, planner_history)
        if not self._valid_plan(plan_obj):
            planner_history.append({"role": "assistant", "content": json.dumps(plan_obj, ensure_ascii=False)})
            planner_history.append({"role": "user", "content": "Plan invalid. Return 1-8 steps maximum; every step needs non-empty id, task, done_when. Do not include cloning or downloading. Return only the required JSON."})
            plan_obj = self._ask(PLANNER_PROMPT, planner_history)
        if not self._valid_plan(plan_obj):
            raise RuntimeError("Planner returned an invalid plan after one repair attempt. No task execution started.")
        plan = {"goal": plan_obj.get("goal", goal), "steps": plan_obj["steps"],
                "verification": plan_obj.get("verification", [])}
        task_id = self.memory.create_task(goal, plan)
        self.memory.event(task_id, "plan", plan)
        print("\n=== EXECUTION PLAN ===")
        for i, step in enumerate(plan["steps"], 1):
            print(f"{i}. {step['task']} [done when: {step['done_when']}]")

        history = [{"role": "user", "content":
            f"Overall goal: {goal}\nPlan: {json.dumps(plan, ensure_ascii=False)}\n"
            f"Workspace root: {self.tools.ws.root}\nStart with step 1. Inspect the existing workspace before making changes."}]
        completed_steps = []
        total_actions = 0
        task_stopped_for_budget = False
        try:
            for index, step in enumerate(plan["steps"], 1):
                if total_actions >= self.max_steps:
                    task_stopped_for_budget = True
                    print("[ForgeAgent] Global action budget reached before next step.")
                    break
                print(f"\n[ForgeAgent] STEP {index}/{len(plan['steps'])}: {step['task']}")
                mark = self.tools.audit_mark()
                history.append({"role": "user", "content":
                    f"CURRENT STEP ONLY ({index}/{len(plan['steps'])}): {json.dumps(step, ensure_ascii=False)}. "
                    "Do not perform actions belonging to later steps. Use only tools appropriate to this step. "
                    "After the done_when condition is met, return step_complete."})
                step_done = False
                # Reporting is not a tool operation. Resolve it from prior audited
                # evidence so a small model cannot turn reporting into repeated run calls.
                if _REPORT_ONLY_RE.search(step["task"]):
                    prior_events = self.tools.events_since(task_audit_mark)
                    file_paths = []
                    for event in prior_events:
                        if event.get("kind") in {"write", "file_verify_success"} and event.get("path"):
                            try:
                                target = self.tools.ws.path(event["path"])
                                if target.is_file():
                                    absolute = str(target)
                                    if absolute not in file_paths:
                                        file_paths.append(absolute)
                            except Exception:
                                pass
                    if _VERIFY_RE.search(step["task"]) and not any(
                        e.get("kind") == "file_verify_success" for e in prior_events
                    ):
                        print("[Warning] Reporting step cannot be satisfied: no deterministic verification evidence exists.")
                        self.memory.event(task_id, "step_unverified", {"step": index, "task": step["task"], "reason": "missing verification evidence"})
                        continue
                    summary = ("Reporting step satisfied from orchestrator evidence. "
                               + ("Verified workspace file(s): " + ", ".join(file_paths) if file_paths
                                  else "No file path evidence was recorded."))
                    print(f"[Step verified] {summary}")
                    self.memory.event(task_id, "step_complete", {"step": index, "summary": summary,
                                       "events": prior_events, "orchestrator_only": True})
                    completed_steps.append(index)
                    continue

                step_signatures = set()
                step_command_count = 0
                completion_rejections = 0
                scope_violations = 0
                # Hard cap prevents one bad model turn from consuming the whole run.
                per_step_budget = min(8, self.max_steps - total_actions)
                for _ in range(per_step_budget):
                    if total_actions >= self.max_steps:
                        task_stopped_for_budget = True
                        break
                    total_actions += 1
                    decision = self._ask(ENGINEER_PROMPT, history)
                    if not isinstance(decision, dict):
                        observation = "Invalid response: expected one JSON object. Return a valid tool action or step_complete."
                        history.append({"role": "user", "content": observation})
                        continue

                    if decision.get("final"):
                        observation = "Premature final report rejected. Continue the CURRENT step and use the required tools."
                        history.append({"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)})
                        history.append({"role": "user", "content": observation})
                        continue

                    if decision.get("step_complete") is True:
                        events = self.tools.events_since(mark)
                        problem = self._step_evidence_error(step["task"], events)
                        if problem:
                            completion_rejections += 1
                            self.memory.event(task_id, "completion_rejected", {"step": index, "reason": problem})
                            if completion_rejections >= 2:
                                print(f"[Warning] Step stopped after repeated unsupported completion claims: {problem}")
                                break
                            history.append({"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)})
                            history.append({"role": "user", "content": "STEP COMPLETION REJECTED: " + problem + " Perform one appropriate tool action, or report a blocker. Do not repeat the completion claim."})
                            continue
                        summary = str(decision.get("summary", "Step completed with tool evidence."))
                        print(f"[Step verified] {summary}")
                        self.memory.event(task_id, "step_complete", {"step": index, "summary": summary, "events": events})
                        completed_steps.append(index)
                        step_done = True
                        break

                    name, args = decision.get("tool"), decision.get("arguments", {})
                    if not isinstance(name, str) or not isinstance(args, dict):
                        observation = "Invalid action schema. Return a valid tool action or step_complete."
                    elif not self._step_tool_policy(step["task"], name):
                        observation = (f"STEP SCOPE BLOCKED: tool '{name}' is not allowed for this step. "
                                      "Only inspect/read tools are allowed in an inspection step; file edits belong in edit steps; "
                                      "process commands belong in test/build steps.")
                        self.memory.event(task_id, "scope_blocked", {"step": index, "tool": name, "arguments": args})
                        scope_violations += 1
                        print(f"[Scope guard] Blocked '{name}' because it is outside the current step.")
                        if scope_violations >= 2:
                            print(f"[Scope guard] Repeated out-of-scope actions; stopping step {index}.")
                            break
                    else:
                        signature = hashlib.sha256(json.dumps([name, args], sort_keys=True).encode()).hexdigest()
                        if signature in step_signatures:
                            observation = "LOOP GUARD: this exact action was already attempted in this step. The step is stopping rather than repeating it."
                            self.memory.event(task_id, "loop_blocked", {"step": index, "tool": name, "arguments": args})
                            print(f"[Loop guard] Repeated action blocked in step {index}; stopping this step.")
                            existing_events = self.tools.events_since(mark)
                            existing_problem = self._step_evidence_error(step["task"], existing_events)
                            if existing_problem is None:
                                summary = "Step accepted using previously captured tool evidence; repeated action was suppressed."
                                self.memory.event(task_id, "step_complete", {"step": index, "summary": summary, "events": existing_events})
                                completed_steps.append(index)
                                step_done = True
                            break
                        step_signatures.add(signature)

                        if name in {"run", "git"}:
                            step_command_count += 1
                            if step_command_count > 2:
                                observation = "COMMAND BUDGET: maximum two process commands per step. Use captured output or report the blocker."
                                self.memory.event(task_id, "command_budget_blocked", {"step": index, "arguments": args})
                                print(f"[Command guard] Per-step command budget reached in step {index}.")
                                existing_events = self.tools.events_since(mark)
                                existing_problem = self._step_evidence_error(step["task"], existing_events)
                                if existing_problem is None:
                                    summary = "Step accepted using previously captured successful command evidence; further commands were blocked."
                                    self.memory.event(task_id, "step_complete", {"step": index, "summary": summary, "events": existing_events})
                                    completed_steps.append(index)
                                    step_done = True
                                break

                        print(f"[Action {total_actions}] {name}: {decision.get('reason', '')}")
                        try:
                            result = self.tools.describe(name, args)
                            if result == "APPROVAL_REQUIRED":
                                command = "git" if name == "git" else args.get("command", "")
                                argv = args.get("args", [])
                                print(f"\nCommand: {command} {' '.join(argv)}")
                                answer = input("Approve execution? [y/N] ").strip().lower()
                                if answer == "y":
                                    observation = self.tools.execute_command(name, args)
                                else:
                                    observation = "User denied command. Do not retry it; report the blocker."
                            else:
                                observation = result
                        except (ToolError, WorkspaceError, TypeError, KeyError, ValueError) as exc:
                            observation = f"TOOL ERROR: {exc}"
                        self.memory.event(task_id, "action", {"tool": name, "arguments": args, "observation": observation[:3000]})

                    history.append({"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)})
                    history.append({"role": "user", "content": f"Tool observation:\n{observation}\nContinue ONLY the current step. Do not repeat an action that was blocked or failed."})

                if not step_done:
                    print(f"[Warning] Step {index} not verified: {step['task']}")
                    self.memory.event(task_id, "step_unverified", {"step": index, "task": step["task"]})
                if task_stopped_for_budget:
                    break

            all_events = self.tools.events_since(task_audit_mark)
            problems = self._task_requirements(goal, all_events)
            if task_stopped_for_budget:
                problems.append(f"Global action budget exhausted ({self.max_steps} model/action turns).")
            history.append({"role": "user", "content":
                "Produce a concise final report. Clearly distinguish verified and unverified work. "
                "Do not invent tests, files, or results. Evidence follows: " +
                json.dumps(all_events[-80:], ensure_ascii=False)})
            try:
                final = self._ask(ENGINEER_PROMPT, history)
                model_report = str(final.get("final", "Model did not provide a final report.")) if isinstance(final, dict) else "Invalid final response."
            except Exception as exc:
                model_report = f"Final model summary unavailable: {exc}"
            verified = not problems and len(completed_steps) == len(plan["steps"])
            status = "verified" if verified else "incomplete_unverified"
            authoritative = (
                "\n\n========== ORCHESTRATOR VERIFICATION ==========\n"
                f"Status: {status}\n"
                f"Verified plan steps: {len(completed_steps)}/{len(plan['steps'])}\n"
                f"Action turns used: {total_actions}/{self.max_steps}\n"
                f"Recorded tool events: {len(all_events)}\n"
                + ("Requirements evidence checks passed." if not problems else "Unmet evidence requirements:\n- " + "\n- ".join(problems))
                + ("\nVerified file(s):\n- " + "\n- ".join(
                    str(self.tools.ws.path(e["path"])) for e in all_events
                    if e.get("kind") == "file_verify_success" and e.get("path")
                ) if any(e.get("kind") == "file_verify_success" for e in all_events) else "")
            )
            print("\n========== FORGEAGENT VERIFIED STATUS ==========" + authoritative)
            print("\n========== MODEL SUMMARY (UNVERIFIED CLAIMS) ==========" + model_report)
            self.memory.event(task_id, "final_report", {"report": model_report, "status": status, "evidence": all_events})
            self.memory.finish(task_id, status)
        except Exception as exc:
            self.memory.event(task_id, "checkpoint", {"error": str(exc), "steps_attempted": total_actions})
            self.memory.finish(task_id, "interrupted")
            print(f"\n[ForgeAgent] Stopped safely: {exc}")
            print(f"Task {task_id} history saved under .forgeagent/memory.sqlite3")

