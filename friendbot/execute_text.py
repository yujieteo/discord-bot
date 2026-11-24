DEFAULT_NAME = "the annoying capybara"
MAX_NAME = 40

VERDICTS = (
    "⚖️ The Capybara Council has heard enough about **{name}**.",
    "⚖️ The jury of ducks has voted. **{name}** must go.",
    "⚖️ After a long nap, the court finds **{name}** too annoying.",
    "⚖️ The hot spring committee has reviewed **{name}**. The answer is no.",
)

METHODS = (
    (
        "🚀 **{name}** is put on a cardboard rocket and launched toward the moon."
        " It waves the whole way up."
    ),
    (
        "🍊 **{name}** is loaded into an orange-powered catapult and flung into a"
        " hot spring three towns away."
    ),
    (
        "📦 **{name}** is packed into a box marked FRAGILE and mailed to"
        " Antarctica, second class."
    ),
    (
        "🎈 Someone ties forty balloons to **{name}**. It floats calmly out of the"
        " server."
    ),
    (
        "🌀 **{name}** is banished to the shadow realm. The shadow realm is a nice"
        " pond with snacks."
    ),
    (
        "🛶 **{name}** is placed on a tiny raft and pushed down the river. It does"
        " not paddle. It does not need to."
    ),
    "📠 **{name}** is faxed to 1997.",
    "🧹 A very large broom sweeps **{name}** out of the channel and under a rug.",
    "🎊 **{name}** is fired out of a confetti cannon and lands in another server.",
    (
        "🐊 Two crocodile bouncers walk **{name}** to the door. They hold it open"
        " politely."
    ),
    "⏸️ **{name}** is put in time-out forever. It thinks this is a nap.",
    ("🧊 **{name}** is frozen in a block of ice for a future generation to deal with."),
    "🛸 Aliens beam **{name}** up. The ship flies away slowly, playing calm music.",
    (
        "🔨 The ban hammer comes down. It is made of foam. **{name}** bounces gently"
        " out of the server."
    ),
    "🗳️ **{name}** is voted off the island. It takes the island with it.",
    "📼 **{name}** is taped over with a cooking show.",
)

AFTERMATH = (
    "-# No capybaras were harmed. It will be back tomorrow, unbothered.",
    "-# The capybara has already forgiven you. It did not notice.",
    "-# Witnesses say it was napping the whole time.",
    "-# Capybaras can be removed. Capybara calm is forever.",
    "-# It left one orange behind. Nobody knows what it means.",
)


def frame_texts(name: str, verdict: str, method: str, aftermath: str) -> list[str]:
    opening = verdict.format(name=name)
    removal = method.format(name=name)
    frames = [
        opening,
        f"{opening}\n\n{removal}",
        f"{opening}\n\n{removal}\n{aftermath}",
    ]
    assert all(name in frame for frame in frames), "every frame names the capybara"
    assert frames[-1].endswith(aftermath), "the last frame ends with the aftermath"
    return frames
