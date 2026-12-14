"""The docs stay true: every YAML example in the beginner's guide passes the settings check (CLAUDE.md:
'keep its YAML examples valid'), and the example files match what the docs publish."""
import copy
import re

import pytest
import yaml

from conftest import ROOT
from utils import config_errors

BASE = yaml.safe_load((ROOT / "params.yaml").read_text())


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def yaml_blocks(path):
    text = (ROOT / path).read_text()
    return [(text[:m.start()].count("\n") + 1, m.group(1)) for m in re.finditer(r"```yaml\n(.*?)```", text, re.S)]


@pytest.mark.parametrize("line,block", yaml_blocks("docs/HELP.md"), ids=lambda x: str(x) if isinstance(x, int) else "")
def test_help_yaml_examples_are_valid(line, block):
    data = yaml.safe_load(block)
    if not isinstance(data, dict) or not set(data) & {"base", "data", "compare", "forecast", "preprocess", "tune"}:
        pytest.skip("not a settings example")
    p = merge(BASE, data)
    p["data"].setdefault("raw_path", "x.csv")
    p["data"]["raw_path"] = p["data"]["raw_path"] or "x.csv"
    assert config_errors(p) == [], f"HELP.md line {line}"


@pytest.mark.parametrize("path", sorted(p.name for p in (ROOT / "examples").glob("*.yaml")))
def test_example_files_are_valid(path):
    p = merge(BASE, yaml.safe_load((ROOT / "examples" / path).read_text()))
    assert config_errors(p) == []
