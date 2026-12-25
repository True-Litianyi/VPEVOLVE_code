import unittest

from vpevolve.vpe_harness.presentation import display_blocks, layout_case
from vpevolve.vpe_harness.tools import ToolDispatcher


class LayerViewTest(unittest.TestCase):
    def test_dataset_identifies_the_layer(self):
        for case_id, layer, name in (("poly_03", 9, "Poly"), ("metal_03", 11, "Metal1")):
            case = {"case_id": case_id, "target_layer": [layer, 0]}
            tools = ToolDispatcher.__new__(ToolDispatcher)
            tools.display_case = layout_case(case)
            self.assertNotIn("layout_layer", case)
            self.assertEqual(tools.display_case["layout_layer"], name)
            prompt = tools.role_prompt("denseopc_options METAL_OPTS")
            self.assertIn(f"{name} (GDS {layer}/0)", prompt)
            self.assertIn("denseopc_options MAIN_OPC", prompt)

    def test_inconsistent_layer(self):
        with self.assertRaises(ValueError):
            layout_case({"case_id": "poly_03", "target_layer": [11, 0]})

    def test_scope_names_are_display_only(self):
        scope = "denseopc_options METAL_OPTS/fragment_layer METAL_SRAF_INITIAL"
        row = {"scope": scope, "id": "145", "line": "fragment_max 0.060"}
        result = display_blocks([row])[0]
        self.assertEqual(row["scope"], scope)
        self.assertEqual(result["id"], row["id"])
        self.assertEqual(result["line"], row["line"])
        self.assertEqual(result["scope"], "denseopc_options MAIN_OPC/fragment_layer ASSIST_INITIAL")
        self.assertEqual(display_blocks(result), result)
        command = "sraf_sites_create -layer METAL_SRAF_INITIAL"
        self.assertEqual(display_blocks(command), command)
