# discord-bot

Basic discord.py bot with one `/ping` command that replies "pong".

1. Create the application and token in the Discord developer portal.
2. Save the token (outside the repository):
   `mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token`
3. Run: `./run.sh`
4. Check: `nix develop -c ./scripts/check.sh` (ruff, pyright strict, no comments).

## Commands (prefix `?`)

- `?8ball <question>`: random custom answer.
- `?8ball add <answer>`, `?8ball remove <answer>`, `?8ball list`: owner only (the Discord application owner).
- `?choose <option>, <option>, ...`: pick one option.
- `?roll <count>d<sides>`: count 1-100, sides 2-1000; shows each result and the total.
- `?award @friend <award name>`: give an award. `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.
- `?duel @friend`: HP fight shown live in one message that the bot edits about every 1.5 s. A friend can be in one duel at a time. Both start at 100 HP, a random friend attacks first, each attack deals 0-20 damage (0 is a miss), and the fight ends at 0 HP. It records wins, losses and the rivalry of the pair. Self-duels and bots are rejected.
- `?profile @friend`: wins, losses, rivalries, missions, boss kills, court verdict counts, death marks and awards.
- `?mission`: the bot sends you today's secret mission by DM, with a target friend. The mission and the target stay the same for the whole day. A mission text can hold `{target}`, which the bot replaces with the target name. Else the DM adds a `Target:` line. `?mission add <text>`, `?mission remove <id>`, `?mission list`: owner only.
- `?claim`: claim today's mission, once per day (also when rejected). The day resets at 00:00 Asia/Singapore. The bot picks a witness (a friend who used the bot before, else any member), who is never your target, and sends the witness your mission text and target by DM. The witness approves or rejects with buttons in that DM within 24 hours. The channel sees the result, but not the mission text. If the bot cannot send the DM, you keep your claim for that day. An approved claim gives 1 mission credit.
- `?court @defendant <claim>`: open a case. The defendant answers with `?defend <one sentence>` within 10 minutes (else "The defendant gave no defence."). The local model judges and leans towards guilty (a weak or missing defence means `GUILTY`, and a bad parse also gives `GUILTY`): `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY` with an explanation of at most 2 sentences. A death penalty gives a fictional execution message and a death mark. Open cases are kept in memory and are lost on restart.
- `?boss`: boss HP, next number and top damage. `?boss start [hp]`: owner only, default 1000 HP. `?hitboss <number>`: in any channel, the next number (starting at 1) deals that much damage. A wrong number or 2 counts in a row from the same friend resets the next number to 1; damage stays. The friend with the last count gets a boss kill.
- `?about`: bot facts measured at run time (version, guilds, members, commands, uptime, CPU, memory, Python, OS, kernel, `?ask` model, and the capy of this server) and an invite link. A value that cannot be read shows `unknown`.
- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`). Reply to a capyslop answer to continue (up to 6 messages, nothing stored). One question runs at a time; waiting ones get a ⏳ reaction. In a server, the reply shows the capy HP, mood, level name, wish, and favourite and worst gift.

### Capy pet (one per server)

- A new capy has 100 HP. HP stays from 1 to the max HP of the level. Capy loses `ceil((max HP − 1) / 12)` HP for each full 10 minutes, so full HP drains to 1 HP in 2 hours at each level. Decay also occurs while the bot is offline (the bot calculates it when it reads the capy).
- Scale: gift, play and mood values below are for max HP 300. The bot multiplies them by `max HP / 300` (×666.67 at level 110).
- `?givecapy <gift>`: give capy a gift (1-100 characters, no limit on count). The local model gives a funniness score from 0 to 10, a real-food flag, a wish match and a short reaction. The bot then draws the HP. A 6% chance gives a deep loss of `−100 × Pareto(4)`. A `49% − 1.5% × score` chance gives a small loss of −1 to −30. Other gifts give +22 to +50. Real food adds +5, and a wish match doubles a positive gift. Each gift gives −300 to +50 HP. Gifts are very volatile with a small mean: a score-5 gift gives about +5 HP on average, and 47% of gifts lose HP. About 20% give +40 or more, 6% give −100 or less, and 0.4% give −200 or less. When the model is down or its reply cannot be read twice, the score is 5.
- `?wants`: the current wish of capy. A gift that matches the wish gets the bonus, and capy then picks a new wish.
- `?play`: a random short game: fetch (type `fetch` in 8 s), a riddle (30 s), or guess the number from 1 to 10 (3 tries). A win gives +10 HP, a loss −3 HP.
- `?capy`: HP bar, level, mood, wish, favourite and worst gift, and the top 5 feeders by total gift HP.
- Mood: the HP sets the base (miserable, grumpy, okay, happy, joyful, ecstatic). The total HP of the last 3 gifts and games moves it 1 step up (+30 or more) or down (−5 or less).
- Level: from the total positive gift HP (eaten HP), on the OSRS XP curve scaled so level 110 needs 200,000 eaten HP. Level L needs `ceil(xp(L) × 200000 / xp(110))` eaten HP, where `xp(L) = floor(Σ_{n=1}^{L−1} floor(n + 300 × 2^(n/7)) / 4)`. The level cap is 110. Max HP is `max(300, eaten HP needed for the level)`, so level 99 has 67,296 max HP and level 110 has 200,000. The name uses one adjective for each 1 bit in the binary level number (level 5 = 101 = **Chonky Chill Capy**). The bot announces a level up in the channel of the gift.

## Message style (ASD-STE100)

- Every fixed message is in `friendbot/messages.py`. `tests/test_messages.py` runs [goosemarklint](https://github.com/yujieteo/goosemarklint) on all of them and fails on an error or when the binary is missing.
- Text from the model (`?ask` replies and court explanations) goes through goosemarklint. On an error the bot asks the model once more with the findings and sends the version with fewer errors. Warnings do not start a retry. When the binary is missing or fails, the bot sends the first reply and logs it.
- The binary comes from `nix develop`. Set `GOOSEMARKLINT` to its path for the service (default: `goosemarklint` on `PATH`).
- `lint/.goosemarklint` holds the allowed words. `friendbot/lint.py` ignores the document rules (`MD*`, bold labels, heading emoji) that do not fit a Discord message.
- Replies from the model are limited to Discord Markdown. `friendbot/discord_md.py` turns tables into lists and removes HTML, images, horizontal rules and footnotes.

## Setup notes

- Enable the **Message Content Intent** and the **Server Members Intent** in the developer portal: Bot, Privileged Gateway Intents.
- Data is stored in SQLite at `DISCORD_BOT_DB` (default `~/.local/share/discord-bot/bot.db`, created on first start, outside the repository).
- Layout: `bot.py` is the entry point. `friendbot/` has one module per feature plus `storage.py`. Tests are in `tests/`.
