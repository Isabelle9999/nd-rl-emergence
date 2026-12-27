"""the package imports, and the logic core imports nothing else from the package"""

import ast
from pathlib import Path

import nd_sandbox


def imports(src: str, pkg: str) -> list[str]:
    out: list[str] = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            up = pkg.split(".")
            base = ".".join(up[: len(up) - n.level + 1]) if n.level else ""
            mod = ".".join(x for x in (base, n.module) if x)
            out += [f"{mod}.{a.name}" for a in n.names]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute | ast.Name):
            name = n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
            if name in ("import_module", "__import__"):
                out.append("nd_sandbox.dynamic")
    return out


def outside(src: str, pkg: str = "nd_sandbox.logic") -> list[str]:
    return [
        m
        for m in imports(src, pkg)
        if m.split(".")[0] == "nd_sandbox" and m.split(".")[1:2] not in (["bounds"], ["logic"])
    ]


def above(src: str, pkg: str) -> list[str]:
    # imports of eval, the one layer above rl, and dynamic ones
    return [
        m
        for m in imports(src, pkg)
        if m.split(".")[:2] == ["nd_sandbox", "eval"] or m == "nd_sandbox.dynamic"
    ]


def test_version():
    assert nd_sandbox.__version__ == "0.0.1"


def test_logic_imports_nothing_else():
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "nd_sandbox" / "logic").rglob("*.py"))
    assert len(files) > 5
    for p in files:
        pkg = ".".join(p.relative_to(root).parts[:-1])
        assert not outside(p.read_text(encoding="utf-8"), pkg), p


def test_layer_rule_bites():
    assert outside("from nd_sandbox.logic import rules\nfrom .. import bounds\nimport re") == []
    for src in (
        "from nd_sandbox.data import splits",
        "from nd_sandbox import (\n    bounds,\n    eval,\n)",
        "from .. import model",
        "from ..rl import grpo",
        "import nd_sandbox.eval.passk",
        "import nd_sandbox",
        "import importlib\nimportlib.import_module('nd_sandbox.data')",
        "__import__('nd_sandbox.rl')",
    ):
        assert outside(src), src
    assert outside("from ... import data", "nd_sandbox.logic.sub") == ["nd_sandbox.data"]
    assert outside("from .. import rules", "nd_sandbox.logic.sub") == []


def test_rl_imports_no_eval():
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "nd_sandbox" / "rl").rglob("*.py"))
    assert len(files) >= 3
    for p in files:
        pkg = ".".join(p.relative_to(root).parts[:-1])
        assert not above(p.read_text(encoding="utf-8"), pkg), p
    rl = "nd_sandbox.rl"
    assert above("from nd_sandbox.rl import grpo\nfrom nd_sandbox.model import sft", rl) == []
    for src in (
        "from nd_sandbox.eval import figures",
        "from nd_sandbox.eval.contract import SEEDS",
        "import nd_sandbox.eval.passk",
        "from nd_sandbox import eval",
        "from ..eval import figures",
        "import importlib\nimportlib.import_module('nd_sandbox.eval')",
    ):
        assert above(src, rl), src
