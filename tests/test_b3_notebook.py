"""用合成运行目录检查第三轮笔记本的跨卡兼容和断点保护。"""

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import colab_round15_lora as trainer


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "prototypes/colab_training/B3_formal_seed2026.ipynb"


class ThirdRunNotebookTest(unittest.TestCase):
    def setUp(self):
        notebook = json.loads(NOTEBOOK.read_bytes())
        self.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
        for source in self.cells.values():
            ast.parse(source)
        self.assertNotIn("gpuType", notebook["metadata"]["colab"])
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.flags = {"epochs": 1, "lr": 0.0002, "max_length": 4096, "save_every": 500,
                      "input_zip_sha256": "input", "model_revision": "rev", "gpu": "NVIDIA L4"}

    def discover(self):
        (self.runs / "formal_config.json").write_text(json.dumps(self.flags))
        package = self.root / "input.zip"
        package.touch()
        ctx = dict(RUNS=self.runs, ZIP=package, expected_zip="input", revision="rev", json=json)
        with redirect_stdout(io.StringIO()):
            exec(self.cells["drive"][self.cells["drive"].index("def read_json"):], ctx)
        return ctx["B3"]

    def test_finds_prior_run_independent_of_gpu(self):
        with self.assertRaisesRegex(RuntimeError, "第二轮"):
            self.discover()
        previous = self.runs / "nvidia-l4/formal_seed123"
        previous.mkdir(parents=True)
        (previous / "run_summary.json").write_text(json.dumps({"mode":"formal","seed":123,"completed_steps":9892}))
        self.assertEqual(self.discover(), self.runs / "formal_seed2026")
        third = self.runs / "some-other-gpu/formal_seed2026"
        third.mkdir(parents=True)
        self.assertEqual(self.discover(), third)
        (self.runs / "formal_seed2026").mkdir()
        with self.assertRaisesRegex(RuntimeError, "多个第三轮"):
            self.discover()

    def test_new_gpu_preserves_manifest_and_rejects_other_changes(self):
        launch = ast.literal_eval(next(n.value for n in ast.parse(self.cells["train"]).body
                                       if isinstance(n,ast.Assign) and n.targets[0].id == "launch"))
        module = ModuleType("colab_round15_lora")
        module.prepare_directory, module.read_json, module.write_json = trainer.prepare_directory, trainer.read_json, trainer.write_json
        module.run, module.arguments = lambda _: None, lambda: None
        gpu = SimpleNamespace(total_memory=16*1024**3,major=8,minor=0)
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _:gpu))
        with patch.dict(sys.modules,{"colab_round15_lora":module,"torch":torch}):
            exec(launch, {})
        path = self.runs / "formal_seed2026"
        first = dict(gpu="example GPU A", seed=2026, versions={"torch":"locked"})
        with redirect_stdout(io.StringIO()):
            module.prepare_directory(path, first)
            original = (path/"run_manifest.json").read_bytes()
            module.prepare_directory(path, dict(first,gpu="example GPU B"))
        self.assertEqual((path/"run_manifest.json").read_bytes(), original)
        self.assertEqual({json.loads(p.read_bytes())["actual_gpu"] for p in path.glob("hardware-*.json")},
                         {"example GPU A","example GPU B"})
        with self.assertRaisesRegex(ValueError,"versions"):
            module.prepare_directory(path, dict(first, versions={"torch":"different"}))
        args = next(n.value for n in ast.parse(self.cells["train"]).body
                    if isinstance(n,ast.Assign) and n.targets[0].id=="args")
        values = [n.value for n in args.elts if isinstance(n,ast.Constant)]
        self.assertIn("formal",values)
        self.assertEqual(values[values.index("--seed")+1],"2026")


if __name__=="__main__":
    unittest.main()
