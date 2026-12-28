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


def test_store_sales_example_matches_results():
    """DOC-1: the published Store Sales results (REFERENCE, HELP 12.5) come from the settings in the examples."""
    import re
    import yaml
    from forecasting import MODELS
    plain, joined = (yaml.safe_load((ROOT / f"examples/{n}.yaml").read_text())["forecast"]
                     for n in ("store_sales", "store_sales_joined"))
    same = lambda f: {k: v for k, v in f.items() if k != "covariates"}   # noqa: E731
    assert same(plain) == same(joined), "the two Store Sales examples should differ only in the joined columns"
    # HELP 12.5 publishes two sets of numbers: the default models, and the example (defaults + TimesFM 3)
    help_text = (ROOT / "docs/HELP.md").read_text()
    published = re.search(r"The default models are ([^;]+);\s*`examples/store_sales.yaml` adds \*\*TimesFM 3\*\*", help_text)
    names = {"seasonal naive": "seasonal_naive", "ETS": "ets", "LightGBM": "lightgbm",
             "Chronos-Bolt small": "chronos_bolt_small"}
    defaults = [names[n.strip()] for n in re.split(r",| and ", published.group(1)) if n.strip()]
    assert defaults == yaml.safe_load((ROOT / "params.yaml").read_text())["forecast"]["models"]
    assert plain["models"] == defaults + ["timesfm3"]
    assert "default models" in (ROOT / "docs/REFERENCE.md").read_text().split("**Store Sales results**")[1][:200]
    assert all(m in MODELS for m in plain["models"])


def test_example_files_named_in_the_docs_exist():
    """DOC-2: README, HELP and REFERENCE only point at example files that are really in the repo."""
    named = set()
    for doc in ("README.md", "docs/HELP.md", "docs/REFERENCE.md"):
        named |= set(re.findall(r"examples/[\w./*-]+", (ROOT / doc).read_text()))
    missing = [n.rstrip(".") for n in sorted(named) if not list(ROOT.glob(n.rstrip(".")))]
    assert missing == [], f"the docs name files that don't exist: {missing}"


PUBLIC_DOCS = ["README.md", "CONTRIBUTING.md", "SECURITY.md", "docs/HELP.md", "docs/REFERENCE.md",
               "docs/LIMITATIONS.md", "docs/ROADMAP.md", "docs/THIRD_PARTY.md", "docs/CHANGELOG.md", "docs/README.md"]


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation removed, spaces to dashes."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("doc", PUBLIC_DOCS)
def test_links_in_public_docs_resolve(doc):
    """Every relative link (and #section) in the published docs points at something that exists."""
    path = ROOT / doc
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)       # code blocks aren't links
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):                                   # http(s), mailto
            continue
        file, _, anchor = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        if not dest.exists():
            broken.append(target)
        elif anchor and dest.suffix == ".md":
            heads = {slug(h) for h in re.findall(r"^#+ (.+)$", dest.read_text(), flags=re.M)}
            if anchor not in heads:
                broken.append(target)
    assert broken == [], f"{doc}: broken links {broken}"


def test_dvc_can_write_its_lock_file():
    """DOC-3: DVC refuses to run when dvc.lock is git-ignored ("dvc.lock is git-ignored"), which broke the
    command-line quick start in a fresh clone. dvc.lock records the last run's data and settings: commit it."""
    import subprocess
    r = subprocess.run(["git", "check-ignore", "-q", "dvc.lock"], cwd=ROOT)
    assert r.returncode == 1, "dvc.lock is git-ignored, so `dvc repro` fails"
