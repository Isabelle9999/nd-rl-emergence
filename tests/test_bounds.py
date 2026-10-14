"""the frozen bounds are exactly these values"""

from nd_sandbox import bounds


def test_bounds():
    assert bounds.ATOMS == ("p", "q", "r", "s")
    assert (bounds.MAX_DEPTH, bounds.K_TRAIN, bounds.N_TRAIN, bounds.BLOCK_SIZE) == (3, 12, 1, 512)
