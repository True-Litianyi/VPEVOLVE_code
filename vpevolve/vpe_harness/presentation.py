import re

from ..evaluator.kernels.common import load
from ..paths import location


_BLOCKS = {
    "METAL_OPTS": "MAIN_OPC",
    "METAL_SRAF_OPTS": "ASSIST_OPTIONS",
    "METAL_SRAF_INITIAL": "ASSIST_INITIAL",
    "METAL_TARGET": "MAIN_TARGET",
}
_SCOPE = re.compile(
    r"(?<!-)\b(denseopc_options |sraf_options |fragment_layer |layer )("
    + "|".join(_BLOCKS)
    + r")\b"
)


def layout_case(case):
    case_id = case.get("case_id")
    if not case_id:
        return dict(case)
    dataset = load(location("data") / "cases.json")
    entry = next((row for row in dataset["cases"] if row["case_id"] == case_id), None)
    if entry is None or entry["target_layer"] != case["target_layer"]:
        raise ValueError("Layout case and target layer do not match the dataset")
    domain = entry["domain"]
    name = {"poly": "Poly", "metal": "Metal1"}.get(domain, domain)
    return dict(case, layout_layer=name)


def display_blocks(value):
    if isinstance(value, str):
        return _SCOPE.sub(lambda m: m[1] + _BLOCKS[m[2]], value)
    if isinstance(value, dict):
        return {display_blocks(k): display_blocks(v) for k, v in value.items()}
    if isinstance(value, list):
        return [display_blocks(item) for item in value]
    return value
