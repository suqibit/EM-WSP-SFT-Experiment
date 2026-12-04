"""用完全合成的数据和状态替身检查训练入口；不导入深度学习库，不运行梯度计算。"""

from contextlib import ExitStack, nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from scripts import colab_round15_lora as runner


class Tokenizer:
    eos_token_id = 7

    @staticmethod
    def apply_chat_template(messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert not tokenize and add_generation_prompt and not enable_thinking
        return messages[0]["content"] + messages[1]["content"]

    @staticmethod
    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(ch) for ch in text]


class State:
    def __init__(self, *args, **kwargs):
        self.step = 0

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        self.step = state["step"]


class Model(State):
    def named_parameters(self):
        return [("lora_A", SimpleNamespace(requires_grad=True))]

    def save_pretrained(self, path, **kwargs):
        path.mkdir()
        (path / "adapter_config.json").write_bytes(b"{}")
        (path / "adapter_model.safetensors").write_text(str(self.step))

    @classmethod
    def from_pretrained(cls, base, path, *, is_trainable):
        assert is_trainable
        model = cls()
        model.step = int((path / "adapter_model.safetensors").read_text())
        return model

    def train(self):
        pass

    def gradient_checkpointing_enable(self, **kwargs):
        pass


class TestColabRound15(unittest.TestCase):
    def test_encoding_and_weighted_validation(self):
        example = runner.encode_example({"user_text": "用户", "canonical_reference": {"值": 1}}, Tokenizer(), "提示")
        self.assertEqual(list(example.tokens)[:example.prefix_length], list(map(ord, "提示用户")))
        self.assertEqual(list(example.tokens)[example.prefix_length:], [*map(ord, '{"值":1}'), 7])
        samples = [runner.Example([], 0), runner.Example([], 0)]
        samples[0].tokens = [3, 1]
        samples[1].tokens = [5, 1, 2, 3]
        samples[0].prefix_length = samples[1].prefix_length = 1
        torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda **_: nullcontext(), float16=None)
        model = MagicMock(side_effect=lambda input_ids, **_: SimpleNamespace(loss=SimpleNamespace(item=lambda: input_ids)))
        with patch.object(runner, "make_batch", side_effect=lambda _, x: (x.tokens[0], None)):
            metrics = runner.validate(torch, model, samples, [0, 1])
        self.assertEqual((metrics["answer_tokens"], metrics["loss"]), (4, (3 + 3 * 5) / 4))

    def test_resume_and_selection_without_gpu(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            weights = model_dir / "fake.safetensors"
            weights.write_bytes(b"synthetic")
            (root / "system_prompt.txt").write_text("示例提示", encoding="utf8")
            splits = {}
            for name, n in (("train", 4), ("val", 2)):
                path = root / f"{name}_candidates.jsonl"
                data = [{"split": name, "skeleton_id": name + str(i), "user_text": f"{name}{i}",
                         "canonical_reference": {"x": i}} for i in range(n)]
                path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")
                splits[name] = {"actual": n, "candidates_sha256": runner.digest(path)}
            runner.write_json(root / "training_data_lock.json", {"splits": splits})
            runtime = MagicMock()
            runtime.cuda.get_device_name.return_value = "模拟设备"
            runtime.cuda.max_memory_allocated.return_value = runtime.cuda.max_memory_reserved.return_value = 1024
            runtime.cuda.get_rng_state.return_value = 8
            runtime.get_rng_state.return_value = 9
            runtime.version.cuda = "模拟"
            runtime.optim.AdamW = runtime.amp.GradScaler = State
            runtime.OutOfMemoryError = MemoryError
            runtime.save.side_effect = lambda data, path: Path(path).write_bytes(pickle.dumps(data))
            runtime.load.side_effect = lambda path, **_: pickle.loads(Path(path).read_bytes())
            libraries = {"torch": runtime, "peft": SimpleNamespace(LoraConfig=lambda **_: None,
                         TaskType=SimpleNamespace(CAUSAL_LM=None), get_peft_model=lambda base, _: base, PeftModel=Model),
                         "transformers": SimpleNamespace(
                         AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer()),
                         Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()))}
            stack.enter_context(patch.dict(sys.modules, libraries))
            stack.enter_context(patch.object(runner.importlib.metadata, "version", return_value="合成版本"))
            stack.enter_context(patch.object(runner, "BASE_SHA256", runner.digest(weights)))
            stack.enter_context(patch.object(runner, "local_run_lock", return_value=nullcontext()))
            stack.enter_context(redirect_stdout(io.StringIO()))

            def fake_step(_, model, optimizer, scaler, params, example):
                self.assertIn("train", "".join(map(chr, example.tokens[:example.prefix_length])))
                self.assertEqual(model.step, optimizer.step)
                self.assertEqual(model.step, scaler.step)
                model.step += 1
                optimizer.step += 1
                scaler.step += 1
                return 1.0, 0

            def fake_validation(_, model, examples, order):
                self.assertTrue(all("val" in "".join(map(chr, x.tokens[:x.prefix_length])) for x in examples))
                return {"loss": 0.5, "samples": len(order), "answer_tokens": len(order) * 8, "seconds": 0.0}

            step = stack.enter_context(patch.object(runner, "update_step", side_effect=fake_step))
            vals = stack.enter_context(patch.object(runner, "validate", side_effect=fake_validation))
            args = ["--data-dir", str(root), "--model-dir", str(model_dir), "--output-dir", str(root / "out")]
            pilot = [*args, "--mode", "pilot", "--steps", "4"]
            runner.run(runner.arguments([*pilot, "--stop-after", "2"]))
            self.assertEqual(step.call_count, 2)
            runner.run(runner.arguments(pilot))
            self.assertEqual((step.call_count, vals.call_count), (4, 1))
            runtime.cuda.set_rng_state.assert_called_once_with(8)
            runtime.set_rng_state.assert_called_once_with(9)
            runner.run(runner.arguments(pilot))
            self.assertEqual((step.call_count, vals.call_count), (4, 1))
            with self.assertRaisesRegex(ValueError, "不一致"):
                runner.run(runner.arguments([*pilot, "--lr", "0.01"]))
            runner.run(runner.arguments([*args, "--mode", "formal", "--epochs", "2"]))
            self.assertEqual((step.call_count, vals.call_count), (12, 3))
            summary = runner.read_json(root / "out/formal_seed42/run_summary.json")
            self.assertEqual((summary["completed_steps"], summary["selected_step"]), (8, 4))
            checkpoint = runner.latest_checkpoint(root / "out/pilot_seed42")
            (checkpoint / "training_state.pt").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                runner.run(runner.arguments(pilot))

    def test_split_and_length_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            row = {"skeleton_id": "sample", "split": "val", "user_text": "例", "canonical_reference": {"a": 1}}
            path.write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "切分"):
                runner.load_split(path, "train", Tokenizer(), "示例", 100, 1, set())
            with self.assertRaisesRegex(ValueError, "超过上限"):
                runner.load_split(path, "val", Tokenizer(), "示例", 2, 1, set())
            with self.assertRaisesRegex(ValueError, "锁定"):
                runner.load_split(path, "val", Tokenizer(), "示例", 100, 2, set())
            with self.assertRaisesRegex(ValueError, "切分"):
                runner.load_split(path, "val", Tokenizer(), "示例", 100, 1, {"sample"})
