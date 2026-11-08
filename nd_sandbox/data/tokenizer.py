"""the fixed vocabulary of the token format: one id per token, round trip exact;
line numbers only up to LINES"""

from nd_sandbox.bounds import ATOMS
from nd_sandbox.logic.verifier import REFS

PAD = "<pad>"
LINES = 34
VOCAB = (
    PAD,
    *["GOAL", "PREMS", "START", "QED", ";", ".", "CLOSE"],
    *"NAOIB",
    *ATOMS,
    *REFS,
    *map(str, range(1, LINES + 1)),
)
IDS = {t: i for i, t in enumerate(VOCAB)}


def encode(text: str) -> list[int]:
    try:
        return [IDS[t] for t in text.split()]
    except KeyError as e:
        raise ValueError(f"token outside the vocabulary: {e.args[0]}") from None


def decode(ids: list[int]) -> str:
    return " ".join(VOCAB[i] for i in ids)
