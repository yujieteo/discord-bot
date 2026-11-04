# discord-bot

Basic discord.py bot with one `/ping` command that replies "pong".

1. Create the application and token in the Discord developer portal.
2. Save the token (outside the repository):

   ```sh
   mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token
   ```

3. Run the bot:

   ```sh
   ./run.sh
   ```

4. Check the code (ruff, pyright strict, no comments):

   ```sh
   nix develop -c ./scripts/check.sh
   ```

## Commands (prefix `?`)

- Cards: each bot message is one Components V2 card with a topic colour. Buttons, pick menus and forms run the `?` command for the friend who presses them. ◀ ▶ buttons page through lists with more than 10 items. The controls go away after 5 minutes. `docs/ui-model.md` has the model and the card rules.
- Channel limit: in the TeXackers server, the bot replies to commands and posts (also scheduled posts) only in #capyslop-only and #all-bots. In other channels of that server, it stays silent. `friendbot/limits.py` keeps the allowed channel ids for each guild id. Other servers have no limit.

- `?award @friend <award name>`: give an award. `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.
- `?profile @friend`: court verdict counts, fictional death marks, capy kills (in this server, or all servers in a DM) and awards. The profile offers a court claim for another friend.
- `?court @defendant <claim>`: open a free comedy case. No wallet, fee, fine, refund or payment exists. The defendant answers with `?defend <one sentence>` within 10 minutes (else "The defendant gave no defence."). The local model judges and leans towards guilty. A weak or missing defence means `GUILTY`, and a bad parse also gives `GUILTY`. The verdict is `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY` with an explanation of at most 2 sentences. A death penalty gives a fictional execution message and a death mark. The bot keeps open cases in memory and loses them on restart. Court verdicts still enter the diary.
- `?aura <friend> <what they did>`: capy measures the aura of a friend from 1 to 10. The friend is a mention, a user id, or a username or display name in this server. An unknown member, a bot or an empty description gets a short help line. The model rates the description from 1 to 10 (the base, 5 when the model is down). The bot then draws the aura from a lognormal distribution with its median at the base and sigma 0.5. It cuts the value to [1, 10] with the inverse CDF and rounds it. A 9 or 10 comes in 1% of draws at base 3, 6.7% at base 5, 15% at base 7 and 26% at base 10. One message shows an aura meter that fills in steps, each 0.8 s, and then the score and one chill line about the description.
- Aura title: an aura of 9 or 10 gives the friend a grand title from the model (at most 120 characters). An example is "Oily Sovereign of the Eternal Lubrication, Champion of the Ever-Lubricated Throne". When the model is down, the bot makes the title from fixed word lists. The bot stores the title with the score, the description and the time in SQLite.
- `?auraboard`: the 5 newest aura titles in this server, with the holder, title, score and description. A new title pushes the oldest one off the board.
- `?about`: bot facts and an invite link. The facts: version, guilds, members, commands, uptime, CPU, memory, Python, OS, kernel, `?ask` model, and the capy of this server. The bot measures them at run time. A value that the bot cannot read shows `unknown`.
- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`). Reply to a capyslop answer to continue (up to 6 messages, nothing stored). One question runs at a time. Waiting ones get a ⏳ reaction. In a server, the reply shows the capy HP, mood, level name, wish, and favourite and worst gift. When capy has a grudge on the friend who asks, capy is sad and confused and asks why, but it is never rude.
- Voice: capy writes in lowercase. Capy is a calm and cosy capybara. Its own small world has hot springs, an orange on its head, naps, warm grass and friends who sit near it. It adds short roleplay actions in asterisks, for example *sinks into the hot spring*, and uses no internet slang. The humour is deadpan: flat, calm and understated lines about absurd or terrible events. At critical moments capy is fully deadpan, with no actions or emoji (still lowercase). These moments are a faint and its last words, a neglect faint, a deep loss and a `GUILTY DEATH PENALTY` verdict. Capy is never rude or angry. The bot lowercases model text, but keeps words in capitals (`GUILTY`, `HP`), code, mentions and links. For each short model line, the bot gives the model 2 or 3 real facts. Each model feature has fixed fallback lines in `friendbot/messages.py` for when the model is down. `?help`, syntax and error lines and the tables stay plain.

### Capy pet (one per server)

- A new capy is level 15 (13 XP) and has 100 HP. Max HP is `max(300, XP needed for the level)`, so level 99 has 67,296 max HP and level 110 has 200,000. HP stays from 0 to the max HP of the level. Capy loses `ceil(max HP / 6)` HP for each full 10 minutes, so full HP drains to 0 HP in 1 hour at each level. Decay also occurs while the bot is offline (the bot calculates it when it reads the capy).
- Scale: gift, play, mood and wake values below are for max HP 300. The bot multiplies them by `max HP / 300` (×666.67 at level 110). XP does not scale.
- Faint: a gift that brings HP to 0 makes capy faint. The channel sees a faint message that names the friend who gave the gift, and that friend gets 1 capy kill in this server. While capy sleeps, `?ask`, `?givecapy` and `?play` show the latest dream (see Dreams) and change nothing, and capy does not beg. After 1 h capy wakes up with 100 HP (calculated on read, so it also works through a restart). The level and XP stay.
- Last words: the faint message adds one deadpan last line about the gift from the model. The facts are the gift text and the name of the giver.
- Neglect: when decay brings HP to 0, capy faints from neglect with the same 1 h sleep. Nobody gets a kill or a grudge. Capy posts one sad line in the channel of the last gift. After a restart, the bot calculates all missed faints on read and posts only one line.
- Dreams: while capy sleeps after a kill faint or a neglect faint, capy dreams. The first dream comes at the faint (for a neglect faint, when the 5-minute capy loop first sees it). Then the loop makes a new dream about each 20 minutes of the sleep. A dream is 1 to 3 outrageous and absurd sentences from the model at temperature 1.2. The facts are the gifts of that day with their givers and up to 3 random museum gifts. They also include the friend who made capy faint (when there is one). Dream text goes through goosemarklint. When the model is down or its reply is bad, capy uses a fixed dream line. The latest dream of each server is in SQLite, so a restart keeps it and does not make an extra dream. While capy sleeps, `?ask` (also as a reply to a capyslop answer), `?givecapy` and `?play` reply with the latest dream and the minutes left. The reply is one message that the bot edits 2 to 3 times, each 1 s, and the dream builds up. These replies make no model call. After capy wakes up, the bot does not show the dreams of that sleep.
- Grudge: a friend whose gift makes capy faint gets a grudge in SQLite. More than one friend can have a grudge. The grudge lasts 24 h from the faint, and a gift does not end it. A new faint by the same friend starts the 24 h again. A restart does not end or extend a grudge. While the grudge is active, each gift reply to that friend adds a sad line. Also `?ask` tells the model that this friend made capy faint. When capy wakes up, capy posts one sad line that names the friend.
- `?givecapy <gift>`: give capy a gift (1-100 characters, no limit on count). The local model gives a funniness score from 0 to 10, a real-food flag, a wish match and a short reaction. The bot then draws the HP. A 12% chance gives a deep loss of `−100 × Pareto(4)`. A `49% − 1.5% × score` chance gives a small loss of −1 to −30. Other gifts give +22 to +50. Real food adds +5, and a wish match doubles a positive gift. Each gift gives −300 to +50 HP. Each gift also gives XP equal to its score (0 to 10), also when it loses HP. A deep loss that does not make capy faint adds one fixed deadpan line. Gifts are volatile with a negative mean: a score-5 gift gives about −5 HP on average, and 54% of gifts lose HP. About 18% give +40 or more, 12% give −100 or less, and 0.7% give −200 or less. When the model is down or the bot cannot read its reply twice, the score is 5.
- Combo: in each server, a gift from a different friend within 2 minutes of the last gift moves the combo one step. The steps are ×1.5, then ×2, then ×3 (the combo stays at ×3). A gift after more than 2 minutes, or from the same friend as the last gift, starts a new chain at ×1. The combo multiplies the gift HP change (gains and losses) before the HP limits and the faint check. It does not change XP. Each step shows a louder shout. While capy sleeps, the combo does not change. The combo state is in SQLite, so a restart keeps it.
- Slot reveal: the gift reply is one message. The bot edits it 3 to 5 times, each 0.7 s, with random HP numbers from the possible range of that gift. Then it shows the real result and the rest of the reply. In about 1 of 4 reveals, the last spin shows a number 1 HP from the top gain or 1 HP from a kill. This is when the real result is not that. The bot draws the real result before the reveal, and the reveal does not change it.
- Begging: when capy HP is less than 20% of max HP, capy begs for food in the channel of the last gift. A loop checks each 5 minutes. The first beg comes when the loop first sees the low HP. The next begs come after 1 h, 2 h, 4 h and 8 h, and then each 8 h. A gift or game that brings HP to 20% or more, or a faint, resets the wait. The beg is a random fixed line with the HP bar. The beg state is in SQLite, so a restart does not send a duplicate beg. When the bot cannot send to the channel, it skips that beg.
- `?museum`: the 10 funniest gifts in this server, by the funniness score of the model. A tie goes to the higher HP change, then to the earlier gift. Each row shows the rank, gift, giver, score and date. Gifts from before this feature have no stored score and are not in the museum.
- `?wants`: the current wish of capy. A gift that matches the wish gets the bonus. Then the model makes the next wish from the previous wish. The new wish is one thing that is more specific and more impossible, for example "a spoon that remembers me". A wish has at most 60 characters. When the model is down, or its wish is too long or the same, capy picks a different wish from the fixed list.
- Diary: once each day in each server, capy posts one diary entry of at most 3 sentences in the channel of the last gift. The time is random, from 10:00 to 22:00 local time. The facts are the events of that day: gifts with the names of the givers, faints and killers, neglect faints, court verdicts. Capy skips a day with no events. The events and the diary time are in SQLite, so a restart does not post twice or skip the day. The 5-minute capy loop sends the diary.
- Chat answers: capy answers a normal message in a server channel with a 37% chance, at most once each 15 minutes in each server. Commands and bot messages get no answer. Capy answers only when the model is free (it does not wait in the queue). The answer is one short cosy, deadpan sentence as a Discord reply. It does not change HP or XP. The 15-minute wait is in memory and starts again after a restart.
- `?play`: a random short game: fetch (type `fetch` in 8 s), a riddle (30 s), or guess the number from 1 to 10 (3 tries). A win gives +10 HP, a loss −3 HP. A game gives no XP and cannot make capy faint (HP stays at 1 or more).
- `?capy`: HP bar, level, XP and the XP to the next level, mood, wish, and favourite and worst gift. It shows the sleep time left when capy fainted. It lists the top 5 feeders by total gift HP and the top 5 killers by capy kills.
- Mood: the HP sets the base (miserable, grumpy, okay, happy, joyful, ecstatic). The total HP of the last 3 gifts and games moves it 1 step up (+30 or more) or down (−5 or less).
- Level: from the XP total in SQLite, on the real OSRS XP table scaled so level 110 needs 200,000 XP. Level L needs `ceil(xp(L) × 200000 / xp(110))` XP, where `xp(L) = floor(Σ_{n=1}^{L−1} floor(n + 300 × 2^(n/7)) / 4)` and `xp(110) = 38,737,661`. Level 15 needs 13 XP, level 99 needs 67,296 and level 110 needs 200,000. The level cap is 110. The level sets the max HP and the scale. The name uses one adjective for each 1 bit in the binary level number (level 5 = 101 = **Chonky Chill Capy**). The bot announces a level up in the channel of the gift.

### Retired features and existing-data upgrade

Duels, CSD wallets, salary, emoji trading, shorts, IPOs, Kalshi simulations and
server prediction markets are retired. No replacement currency, payout or
compensation exists. Automatic court suggestions after faints are removed.
Historical diary/news and existing Discord messages stay unchanged.

Existing databases containing retired tables deliberately refuse startup until
an approved offline migration completes. See [the cutover runbook](docs/economy-retirement.md)
for private backup, isolated restoration, table deletion and automatic expiry
seven days after successful deployment. This change does not tune pet fainting;
the resilient-pet and reaction-first changes are separate.

## Message style (ASD-STE100)

- Every fixed message is in `friendbot/messages.py`. `tests/test_messages.py` runs [goosemarklint](https://github.com/yujieteo/goosemarklint) on all of them and fails on an error or when the binary is missing.
- Text from the model goes through goosemarklint. This includes `?ask` replies, court explanations, gift reactions, last words, wishes, diary entries, chat answers, dreams and aura lines. Only the Markdown rules for broken headings, links, emphasis and tables (`MARKDOWN_RULES` in `friendbot/lint.py`) count. The STE and LLM rules do not apply to the capy voice. On a Markdown error the bot asks the model once more with the findings and sends the version with fewer errors. Warnings do not start a retry. When the binary is missing or fails, the bot sends the first reply and logs it.
- The binary comes from `nix develop`. Set `GOOSEMARKLINT` to its path for the service (default: `goosemarklint` on `PATH`).
- `lint/.goosemarklint` holds the allowed words. `friendbot/lint.py` ignores the document rules (`MD*`, bold labels, heading emoji) that do not fit a Discord message.
- The bot limits replies from the model to Discord Markdown. `friendbot/discord_md.py` turns tables into lists and removes HTML, images, horizontal rules and footnotes.

## Kokoro speech runtime

[Shared desktop CPU worker](docs/kokoro-worker.md) documents the isolated
installation, persistent synthesis protocol and measured cold/warm timings.
This runtime does not yet change bot replies or post audio to Discord.

## Setup notes

- Enable the **Message Content Intent** and the **Server Members Intent** in the developer portal: Bot, Privileged Gateway Intents.
- The bot stores data in SQLite at `DISCORD_BOT_DB` (default `~/.local/share/discord-bot/bot.db`, created on first start, outside the repository).
- Layout: `bot.py` is the entry point. `friendbot/` has one module per feature plus `storage.py`. Tests are in `tests/`.
