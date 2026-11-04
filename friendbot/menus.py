from friendbot.ui import Action, Field

STOCK = Field("Emoji or index", "the emoji, or the word index")
COUNT = Field("Count", "10")
SIDE = Field("Side", "yes or no")
AMOUNT = Field("CSD", "50")

GIVE = Action(
    "🎁 Give a gift",
    "givecapy",
    (Field("Gift", "a big watermelon", long=True),),
    main=True,
)
PLAY = Action("🎲 Play", "play")
WANTS = Action("✨ Wish", "wants")
MUSEUM = Action("🏛️ Museum", "museum")
BUY = Action("📈 Buy", "buy", (STOCK, COUNT), main=True)
SELL = Action("📉 Sell", "sell", (STOCK, COUNT))
SHORT = Action("🩳 Short", "short", (STOCK, COUNT))
COVER = Action("🧯 Cover", "cover", (STOCK, COUNT))
PORTFOLIO = Action("💼 Portfolio", "portfolio")
FORBES = Action("💰 Forbes", "forbes")
BETS = Action("🎰 Bets", "bets")
MARKETS = Action("🔮 Markets", "markets")
PROPOSE = Action(
    "🔮 Propose",
    "propose",
    (Field("Question and date", "will sam finish the project by friday", long=True),),
)
DEFEND = Action(
    "🛡️ Defend",
    "defend",
    (Field("Defence", "one sentence", long=True),),
    main=True,
)


def bet(ticker: str, label: str) -> Action:
    return Action(f"{ticker}: {label}", f"bet {ticker}", (SIDE, AMOUNT))


def trade(market: int, question: str) -> Action:
    return Action(f"#{market}: {question}", f"trade {market}", (SIDE, AMOUNT))


def evidence(market: int) -> Action:
    proof = Field("Evidence", "what you saw", long=True)
    return Action("🧾 Evidence", f"evidence {market}", (proof,), main=True)


def bid(emoji: str) -> Action:
    fields = (Field("Price", "1.50"), COUNT)
    return Action("🔔 Bid", f"bid {emoji}", fields, main=True)


def duel(user: int) -> Action:
    return Action("⚔️ Duel", f"duel <@{user}>", main=True)


def sue(user: int) -> Action:
    claim = Field("Claim", "what they did", long=True)
    return Action("⚖️ Sue", f"court <@{user}>", (claim,))


def portfolio(user: int) -> Action:
    return Action("💼 Portfolio", f"portfolio <@{user}>")


def bets(user: int) -> Action:
    return Action("🎰 Bets", f"bets <@{user}>")


def help_for(command: str) -> Action:
    return Action("❔ Help", f"help {command}")


def texts() -> list[str]:
    fixed = [GIVE, PLAY, WANTS, MUSEUM, BUY, SELL, SHORT, COVER, PORTFOLIO]
    fixed += [FORBES, BETS, MARKETS, PROPOSE, DEFEND, bid("x"), duel(1), sue(1)]
    fixed += [evidence(1), bet("X", "y"), trade(1, "y"), help_for("x")]
    found: list[str] = []
    for action in fixed:
        found.append(action.label)
        found.extend(f"{f.label}: {f.hint}" for f in action.fields)
    return found
