# discord-bot

Basic discord.py bot with one `/ping` command that replies "pong".

1. Create the application and token in the Discord developer portal.
2. Save the token (outside the repository):
   `mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token`
3. Run: `./run.sh`
4. Check: `nix develop -c ./scripts/check.sh` (ruff, pyright strict, no comments).

## Commands (prefix `?`)

- `?award @friend <award name>`: give an award. `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.
- `?duel @friend`: HP fight shown live in one message that the bot edits about every 1.5 s. A friend can be in one duel at a time. Both start at 100 HP, a random friend attacks first, each attack deals 0-20 damage (0 is a miss), and the fight ends at 0 HP. A hit has a 10% chance to be a critical hit (`CRIT`, 2x damage) and a 10% chance to poison the target. Poison takes 3 HP at the start of each of the next 3 turns of the target, and a new poison sets the count back to 3. Both friends have the same chances, so each friend has a 50% chance to win. After the fight, capy says one absurd and kind line about the loser from the local model at temperature 1.2, or a fixed line when the model is down. It records wins, losses and the rivalry of the pair. Self-duels and bots are rejected.
- `?profile @friend`: wins, losses, rivalries, court verdict counts, death marks, capy kills (in this server, or in all servers in a DM) and awards.
- `?court @defendant <claim>`: open a case. The defendant answers with `?defend <one sentence>` within 10 minutes (else "The defendant gave no defence."). The local model judges and leans towards guilty (a weak or missing defence means `GUILTY`, and a bad parse also gives `GUILTY`): `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY` with an explanation of at most 2 sentences. A death penalty gives a fictional execution message and a death mark. Open cases are kept in memory and are lost on restart.
- `?about`: bot facts measured at run time (version, guilds, members, commands, uptime, CPU, memory, Python, OS, kernel, `?ask` model, and the capy of this server) and an invite link. A value that cannot be read shows `unknown`.
- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`). Reply to a capyslop answer to continue (up to 6 messages, nothing stored). One question runs at a time; waiting ones get a ⏳ reaction. In a server, the reply shows the capy HP, mood, level name, wish, and favourite and worst gift. When capy has a grudge on the friend who asks, capy is sad and confused and asks why, but it is never rude.

### Capy pet (one per server)

- A new capy is level 15 (13 XP) and has 100 HP. Max HP is `max(300, XP needed for the level)`, so level 99 has 67,296 max HP and level 110 has 200,000. HP stays from 0 to the max HP of the level. Capy loses `ceil(max HP / 6)` HP for each full 10 minutes, so full HP drains to 0 HP in 1 hour at each level. Decay also occurs while the bot is offline (the bot calculates it when it reads the capy).
- Scale: gift, play, mood and wake values below are for max HP 300. The bot multiplies them by `max HP / 300` (×666.67 at level 110). XP does not scale.
- Faint: a gift that brings HP to 0 makes capy faint. The channel sees a faint message that names the friend who gave the gift, and that friend gets 1 capy kill in this server. While capy sleeps, `?givecapy` and `?play` show the minutes left and change nothing, and capy does not beg. After 1 h capy wakes up with 100 HP (calculated on read, so it also works through a restart). The level and XP stay.
- Neglect: when decay brings HP to 0, capy faints from neglect with the same 1 h sleep. Nobody gets a kill or a grudge. Capy posts one sad line in the channel of the last gift. After a restart, the bot calculates all missed faints on read and posts only one line.
- Grudge: a friend whose gift makes capy faint gets a grudge in SQLite. More than one friend can have a grudge. The grudge ends when that friend gives a gift that adds HP. While the grudge is active, a gift reply to that friend adds a sad line, and `?ask` tells the model that this friend made capy faint. When capy wakes up, capy posts one sad line that names the friend.
- Court hint: for each kill, at a random time 10 to 120 minutes after the faint, capy posts in the channel of the gift. It asks a neutral friend to open `?court @killer <claim>`. The neutral friend is a server member who gave capy a gift, is not the killer, and has the fewest capy kills (random on a tie). Capy itself never sues. The bot skips the hint when the grudge ended or when there is no neutral friend. The state is in SQLite, so a restart does not repeat or lose the hint.
- `?givecapy <gift>`: give capy a gift (1-100 characters, no limit on count). The local model gives a funniness score from 0 to 10, a real-food flag, a wish match and a short reaction. The bot then draws the HP. A 12% chance gives a deep loss of `−100 × Pareto(4)`. A `49% − 1.5% × score` chance gives a small loss of −1 to −30. Other gifts give +22 to +50. Real food adds +5, and a wish match doubles a positive gift. Each gift gives −300 to +50 HP. Each gift also gives XP equal to its score (0 to 10), also when it loses HP. Gifts are very volatile with a negative mean: a score-5 gift gives about −5 HP on average, and 54% of gifts lose HP. About 18% give +40 or more, 12% give −100 or less, and 0.7% give −200 or less. When the model is down or its reply cannot be read twice, the score is 5.
- Combo: in each server, a gift within 2 minutes of the last gift, from a different friend, moves the combo one step: ×1.5, then ×2, then ×3 (the combo stays at ×3). A gift after more than 2 minutes, or from the same friend as the last gift, starts a new chain at ×1. The combo multiplies the gift HP change (gains and losses) before the HP limits and the faint check. It does not change XP. Each step shows a louder shout. While capy sleeps, the combo does not change. The combo state is in SQLite, so a restart keeps it.
- Slot reveal: the gift reply is one message. The bot edits it 3 to 5 times, each 0.7 s, with random HP numbers from the possible range of that gift. Then it shows the real result and the rest of the reply. In about 1 of 4 reveals, the last spin shows a number 1 HP from the top gain or 1 HP from a kill, when the real result is not that. The bot draws the real result before the reveal, and the reveal does not change it.
- Begging: when capy HP is less than 20% of max HP, capy begs for food in the channel of the last gift. A loop checks each 5 minutes. The first beg comes when the loop first sees the low HP. The next begs come after 1 h, 2 h, 4 h and 8 h, and then each 8 h. A gift or game that brings HP to 20% or more, or a faint, resets the wait. The beg is a random fixed line with the HP bar. The beg state is in SQLite, so a restart does not send a duplicate beg. When the bot cannot send to the channel, it skips that beg.
- `?wants`: the current wish of capy. A gift that matches the wish gets the bonus, and capy then picks a new wish.
- `?play`: a random short game: fetch (type `fetch` in 8 s), a riddle (30 s), or guess the number from 1 to 10 (3 tries). A win gives +10 HP, a loss −3 HP. A game gives no XP and cannot make capy faint (HP stays at 1 or more).
- `?capy`: HP bar, the sleep time left when capy fainted, level, XP and the XP to the next level, mood, wish, favourite and worst gift, the top 5 feeders by total gift HP, and the top 5 killers by capy kills.
- Mood: the HP sets the base (miserable, grumpy, okay, happy, joyful, ecstatic). The total HP of the last 3 gifts and games moves it 1 step up (+30 or more) or down (−5 or less).
- Level: from the XP total in SQLite, on the real OSRS XP table scaled so level 110 needs 200,000 XP. Level L needs `ceil(xp(L) × 200000 / xp(110))` XP, where `xp(L) = floor(Σ_{n=1}^{L−1} floor(n + 300 × 2^(n/7)) / 4)` and `xp(110) = 38,737,661`. Level 15 needs 13 XP, level 99 needs 67,296 and level 110 needs 200,000. The level cap is 110. The level sets the max HP and the scale. The name uses one adjective for each 1 bit in the binary level number (level 5 = 101 = **Chonky Chill Capy**). The bot announces a level up in the channel of the gift.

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
