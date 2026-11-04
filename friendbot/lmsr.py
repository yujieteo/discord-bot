import math

LIQUIDITY = 200.0
LOW = 0.01
HIGH = 0.99


def cost(q_yes: float, q_no: float, b: float = LIQUIDITY) -> float:
    top = max(q_yes, q_no)
    return top + b * math.log(math.exp((q_yes - top) / b) + math.exp((q_no - top) / b))


def yes_price(q_yes: float, q_no: float, b: float = LIQUIDITY) -> float:
    return 1 / (1 + math.exp((q_no - q_yes) / b))


def price(q_yes: float, q_no: float, side: str, b: float = LIQUIDITY) -> float:
    yes = yes_price(q_yes, q_no, b)
    raw = yes if side == "yes" else 1 - yes
    return min(HIGH, max(LOW, round(raw, 2)))


def shares_for(
    q_yes: float, q_no: float, side: str, amount: float, b: float = LIQUIDITY
) -> float:
    mine, other = (q_yes, q_no) if side == "yes" else (q_no, q_yes)
    total = cost(mine, other, b) + amount
    return other + b * math.log(math.expm1((total - other) / b)) - mine
