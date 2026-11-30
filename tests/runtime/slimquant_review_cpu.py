import ast
import copy
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from typing import Iterable, cast
from unittest.mock import patch

import torch


state = runpy.run_path(str(Path(__file__).with_name("slimquant_metadata_cpu.py")))
ROOT, SOURCE, Config = state["ROOT"], state["SOURCE"], state["Config"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method(path, class_name, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = copy.deepcopy(next(n for n in cls.body if getattr(n, "name", None) == name))
    node.decorator_list = []
    exec(compile("from __future__ import annotations\n" + ast.unparse(node), str(path), "exec"), namespace)
    return namespace[name]


registry = load_module("review_quant_registry", ROOT / "hcu_sglang/layers/quantization/registry.py")
hooks = load_module("review_native_hooks", SOURCE / "plugins/hook_registry.py")
registered = []
capture = ModuleType("sglang.srt.plugins.hook_registry")
capture.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
capture.HookType = hooks.HookType
with patch.dict(sys.modules, {capture.__name__: capture}):
    registry.register_hooks()

loader_scope = {"cast": cast, "Iterable": Iterable}
get_all = method(SOURCE / "model_loader/loader.py", "DefaultModelLoader", "_get_all_weights", loader_scope)
update = method(SOURCE / "model_executor/model_runner_components/weight_updater.py",
                "WeightUpdater", "update_weights_from_disk", {})


class Loader:
    class Source:
        @staticmethod
        def init_new(config, model):
            return config

    _get_all_weights = get_all

    def __init__(self, weights):
        self.weights = weights

    def _get_weights_iterator(self, source):
        yield from self.weights


loader_scope["DefaultModelLoader"] = Loader


class Runner:
    update_weights_from_disk = update

    def __init__(self, model):
        self.model = model
        self.model_config = SimpleNamespace(model_path="original-checkpoint")
        self.original_entered = False

    def get_model(self):
        return self.model

    def _assert_weight_cache_inactive(self, operation):
        self.original_entered = True
        raise LookupError("original updater reached")


modules = {}
for name in ("sglang", "sglang.srt", "sglang.srt.model_loader", "sglang.srt.model_executor",
             "sglang.srt.model_executor.model_runner_components"):
    module = ModuleType(name)
    module.__path__ = []
    modules[name] = module
loader_module = ModuleType("sglang.srt.model_loader.loader")
loader_module.DefaultModelLoader = Loader
updater_module = ModuleType("sglang.srt.model_executor.model_runner_components.weight_updater")
updater_module.WeightUpdater = Runner
modules[loader_module.__name__] = loader_module
modules[updater_module.__name__] = updater_module
with patch.dict(sys.modules, modules):
    selected = [(target, callback, kind) for target, callback, kind in registered
                if target.endswith(("._get_all_weights", ".update_weights_from_disk"))]
    assert len(selected) == 2
    for target, callback, kind in selected:
        hooks.HookRegistry.register(target, callback, kind)
    hooks.HookRegistry.apply_hooks()

legacy = Config.from_config({"quant_method": "slimquant_w4a8"})
weight = torch.tensor([[4]], dtype=torch.int8)
scale = torch.tensor([[0.25]])
raw = [("linear.weight", weight), ("linear.weight_scale", scale)]
model = torch.nn.Module()
model.linear = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
model.quant_config = legacy
with torch.no_grad():
    model.linear.weight.copy_(weight)
assert model.linear(torch.ones(1, 1, dtype=torch.bfloat16)).item() == 4
for order in (raw, list(reversed(raw))):
    tensors = dict(Loader(order)._get_all_weights(SimpleNamespace(), model))
    assert set(tensors) == {"linear.weight"}
    with torch.no_grad():
        model.linear.weight.copy_(tensors["linear.weight"])
    assert model.linear(torch.ones(1, 1, dtype=torch.bfloat16)).item() == 1
expert = "model.layers.0.mlp.experts.0.gate_proj.weight"
converted = dict(legacy.convert_weights([(expert, weight), (expert + "_scale", scale)]))
assert converted[expert] is weight and converted[expert + "_scale"] is scale
for orphan in ([raw[0]], [raw[1]]):
    try:
        list(legacy.convert_weights(orphan))
    except ValueError as exc:
        assert "Unpaired" in str(exc)
    else:
        raise AssertionError("Incomplete legacy checkpoint accepted")

for config in (legacy, Config.from_config({"w4_dir": True, "moe_int8_layers": [45]})):
    model.quant_config = config
    runner = Runner(model)
    before = model.linear.weight.detach().clone()
    ok, message = runner.update_weights_from_disk("new-checkpoint", "safetensors", recapture_cuda_graph=True)
    assert not ok and "unsupported" in message
    assert not runner.original_entered
    assert runner.model_config.model_path == "original-checkpoint"
    assert torch.equal(model.linear.weight, before)
model.quant_config = None
runner = Runner(model)
try:
    runner.update_weights_from_disk("new-checkpoint", "safetensors")
except LookupError as exc:
    assert str(exc) == "original updater reached" and runner.original_entered
else:
    raise AssertionError("Other providers did not reach the original updater")

print(json.dumps({"legacy_unfixed_output": 4, "legacy_fixed_output": 1,
                  "weights_and_scales_both_orders": True, "experts_preserved": True,
                  "missing_pairs_rejected": True, "actual_upstream_cold_iterator": True,
                  "actual_upstream_online_entry_hooked": True,
                  "online_update_rejected_before_mutation": True,
                  "other_provider_fallback": True, "gpu_validation": "not run"}, indent=2))
