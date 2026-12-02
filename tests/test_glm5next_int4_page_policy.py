import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class PagePolicyTests(unittest.TestCase):
    def resolve(self, *, hcu=True, glm=True, quant="slimquant_w4a8", kpool=4, fp8=False, dsa=True):
        path = Path(__file__).resolve().parents[1] / "hcu_sglang/server_args_hooks.py"
        tree = ast.parse(path.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "after_deepseek_family_overrides")
        policy = ModuleType("hcu_sglang.glm5_next_policy")
        policy.is_glm5_next_hcu = lambda config: glm
        policy.uses_glm5_flash_fp8_kpool = lambda args, config: fp8
        config = ModuleType("sglang.srt.configs.model_config")
        config.is_deepseek_dsa = lambda value: dsa
        config.get_dsa_index_kpool = lambda value: kpool
        scope = {"is_hcu": lambda: hcu, "Any": object}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
        with patch.dict(sys.modules, {policy.__name__: policy, config.__name__: config}):
            return scope[function.name]({}, SimpleNamespace(quantization=quant), object())

    def test_int4_pool4_has_physical_page64(self):
        result = self.resolve()
        self.assertEqual(result["page_size"], 256)
        self.assertEqual(result["page_size"] // 4, 64)

    def test_other_int4_dsa_keeps_page64(self):
        self.assertEqual(self.resolve(glm=False)["page_size"], 64)

    def test_nonpooled_glm_keeps_page64(self):
        self.assertEqual(self.resolve(kpool=1)["page_size"], 64)

    def test_fp8_policy_is_preserved(self):
        self.assertEqual(self.resolve(quant="compressed_tensors", fp8=True)["page_size"], 256)

    def test_non_hcu_and_non_dsa_do_not_override(self):
        self.assertEqual(self.resolve(hcu=False), {})
        self.assertEqual(self.resolve(dsa=False), {})


if __name__ == "__main__":
    unittest.main()
