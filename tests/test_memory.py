import tempfile
import unittest
from pathlib import Path
from forgeagent.memory import Memory

class MemoryTests(unittest.TestCase):
    def test_task_history_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = Memory(Path(tmp))
            task_id = mem.create_task("test goal", {"steps": []})
            mem.event(task_id, "checkpoint", {"step": 1})
            mem.finish(task_id, "interrupted")
            self.assertEqual(mem.recent()[0]["status"], "interrupted")

if __name__ == "__main__": unittest.main()
