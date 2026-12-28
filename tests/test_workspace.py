import tempfile
import unittest
from pathlib import Path
from forgeagent.workspace import Workspace, WorkspaceError

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Workspace(Path(self.tmp.name))
    def tearDown(self): self.tmp.cleanup()
    def test_write_read_and_tree(self):
        self.ws.write("src/main.py", "print('hello')\n")
        self.assertIn("hello", self.ws.read("src/main.py"))
        self.assertIn("main.py", self.ws.tree())
    def test_path_traversal_rejected(self):
        with self.assertRaises(WorkspaceError): self.ws.path("../outside.txt")
    def test_replace_requires_unique_match(self):
        self.ws.write("a.txt", "alpha beta")
        self.ws.replace("a.txt", "alpha", "gamma")
        self.assertEqual(self.ws.read("a.txt"), "gamma beta")
        with self.assertRaises(WorkspaceError): self.ws.replace("a.txt", "missing", "x")
    def test_search(self):
        self.ws.write("src/a.py", "def calculate():\n    return 42\n")
        self.assertIn("calculate", self.ws.search("calculate"))

if __name__ == "__main__": unittest.main()
