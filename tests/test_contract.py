"""the contract is frozen, its rule of three matches its confidence, and the splits use it"""

import hashlib
import math
from pathlib import Path

import pytest

from nd_sandbox.data import splits
from nd_sandbox.eval import contract
from nd_sandbox.logic.verifier import LOCAL, REFS

FROZEN = "96d83d29cca7ab209b945e0a87d15627dca8df77b04fd203cd3327757e64706f"


def test_frozen():
    assert hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest() == FROZEN


def test_rule_of_three():
    assert -math.log(1 - contract.CONFIDENCE) == pytest.approx(contract.RULE_OF_THREE, abs=0.01)


def test_splits_use_it():
    assert splits.RL_MIN == contract.RL_TEST_MIN
    assert splits.TOL == contract.SMD_MAX


def test_order():
    scope = set(REFS) - set(LOCAL) - {"PREM", "ASSUME"}
    named = [r for group in contract.ORDER for r in group if r.isupper()]
    assert sorted(named) == sorted(scope)
