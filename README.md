# Capyslop

Capyslop is a Discord pet bot with gifts, games, aura, a comedy court, drawings and spoken `?ask` answers.

1. Create the application and token in the Discord developer portal.

2. Save the token (outside the repository):

   ```sh
   mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token
   ```

3. Run the bot:

   ```sh
   ./run.sh
   ```

   The launcher supplies the Git version for `?about`.
   A direct `python bot.py` launch shows `unknown` unless the environment provides `CAPYSLOP_VERSION`.

4. Run the code checks:

   ```sh
   nix develop -c ./scripts/check.sh
   ```

   The gate runs strict Ruff and Pyright, comment and shell checks, pinned Blueprint rules and tests.
   [Code checks](docs/validation.md) lists the source, strict limits and known tool gaps.
   A failed Blueprint stage stays failed even when all tests pass.
   The tests replay fixed engagement scenarios with seeded randomness.
   To compare those scenarios with an earlier commit, run `scripts/replay-engagement <full-commit-id>`.
   For gift scenes, run `scripts/replay-scenes <full-commit-id>`.
   For aura titles, run `scripts/replay-aura <full-commit-id>`.
   For persona and context, run `scripts/replay-persona <full-commit-id>`.
   For character and failure behavior, run `scripts/replay-ethos <full-commit-id>`.
   To compare real local model outputs, see [capy character and care](docs/capy-character.md).
   A changed output exits with status 1 and shows the diff for review.
   These offline cases do not measure real Discord engagement.

## Commands (prefix `?`)

- Cards: each bot message is one Components V2 card with a topic colour.
  Buttons, pick menus and forms run the `?` command for the friend who presses them.
  ◀ ▶ buttons page through lists with more than 10 items.
  The controls go away after 5 minutes.
  `docs/ui-model.md` has the model and the card rules.

- Channel limit: in the TeXackers server, the bot replies to commands and posts (also scheduled posts) only in #capyslop-only and #all-bots.
  In other channels of that server, it stays silent.
  `friendbot/limits.py` keeps the allowed channel ids for each guild id.
  Other servers have no limit.

- `?award @friend <award name>`: give an award.
  `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.

- `?profile @friend`: court verdict counts, fictional death marks, capy kills (in this server, or all servers in a DM) and awards.
  The profile offers a court claim for another friend.

- `?court @defendant <claim>`: open a free comedy case.
  No wallet, fee, fine, refund or payment exists.
  The defendant answers with `?defend <one sentence>` within 10 minutes (else "The defendant gave no defence.").
  The local model judges and leans towards guilty.
  A weak or missing defence means `GUILTY`, and a bad parse also gives `GUILTY`.
  The verdict is `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY` with an explanation of at most 2 sentences.
  A death penalty gives a fictional execution message and a death mark.
  The bot keeps open cases in memory and loses them on restart.
  Court verdicts still enter the diary.

- `?aura <friend> <what they did>`: capy measures the aura of a friend from 1 to 10.
  The friend is a mention, a user id, or a username or display name in this server.
  An unknown member, a bot or an empty description gets a short help line.
  The model rates the description from 1 to 10 (the base, 5 when the model is down).
  The bot then draws the aura from a lognormal distribution with its median at the base and sigma 0.5.
  It cuts the value to [1, 10] with the inverse CDF and rounds it.
  A 9 or 10 comes in 1% of draws at base 3, 6.7% at base 5, 15% at base 7 and 26% at base 10.
  One message shows an aura meter that fills in steps, each 0.8 s, and then the score and one chill line about the description.

- Aura title: every aura measurement gives the friend a funny title from the model (at most 120 characters).
  For a duck that received a receipt, an example is "Royal Auditor of Suspicious Ducks".
  When the model is down, the title uses a safe version of the described act or fixed word lists.
  The bot stores the title with the score, the description and the time in SQLite.

- `?auraboard`: the 5 newest aura titles in this server, with the holder, title, score and description.
  A new title pushes the oldest one off the board.
  The board offers a Give an aura title button to rate another friend.

- `?draw <words>`: capy draws with a local image model ([runtime and limits](docs/image-worker.md)).
  Choose an artist with `?draw Pip, a duck` or `?ask Karen, draw a duck`.
  Grandpa uses sepia crayons, Pip blue inventor sketches, Mabel watercolor collages,
  Pebble bright finger paint, and Karen precise inspection diagrams.
  Self-portraits include the chosen capybara's visible features.
  A new plain `?draw` uses Grandpa. Replies inherit the selected capybara.
  Text and drawing-error cards identify the artist and preserve reply continuity.
  The same drawing also comes from `?ask draw <words>`, from every `?givecapy` gift and from the dream that capy shows to a `?givecapy` while asleep.
  Sexual, nudity and gore words get a fixed refusal.
  One picture runs at a time, at most 3 wait, then capy says it is busy.
  Setup: `./scripts/fetch-image-model.sh`.

- `?about`: bot facts and an invite link.
  The facts: version, guilds, members, commands, uptime, CPU, memory, Python, OS, kernel, `?ask` model, and the capy of this server.
  The bot measures them at run time.
  A value that the bot cannot read shows `unknown`.

- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`).
  Reply to a capyslop answer to continue (up to 6 messages).
  The bot does not store the conversation text, but it keeps text-free turn metadata in SQLite.
  For a new server conversation, a hash of the message ID selects one of two prompt wordings.
  Replies keep that wording through the chain.
  Stored turn records do not include the prompt version, so earlier and later wording tests need separate analysis.
  The wordings allow a playful twist or a small choice. Commands are explained only when asked.
  A short reply or a gap over 10 minutes can add an optional playful hook with a 50% chance.
  The prompt asks capy to skip hooks for serious topics and conversation endings.
  A small set of common goodbye, thanks and stop messages suppress hooks and command suggestions in code.
  The bot does not repeat a hook when it has the preceding turn's record.
  A long conversation alone does not trigger a hook.
  One question runs at a time.
  Waiting ones get a ⏳ reaction.
  The model receives shared server pet HP, mood, level and wish as untrusted game data.
  It does not receive everyone else's gift history on every turn.
  At most one relevant gift, aura title or museum contribution from the current speaker
  in the current server can be supplied as an optional callback.
  Recall considers the newest 12 gifts and 12 aura titles within 90 days.
  It uses topic overlap, quotes data as JSON, and never fetches other members' source text.
  A persisted 10-minute cooldown and the last five source IDs suppress repeated callbacks.
  A callback is recorded only after the text card is sent. Model or Discord failures do not consume it.
  Missing recall evidence is stated plainly. No shared history is invented.
  These controls limit retrieved evidence, not a model's ability to make a mistake.

- Spoken answers ([runtime and checks](docs/native-speech.md)): after each `?ask` answer and reply continuation, capy posts a separate native Discord voice message.
  The text card remains the transcript.
  Capybara speech uses Onyx, the deepest installed male voice, lowered by 2 semitones and slowed to speed 0.8 for an old, weary sound.
  Asterisk-wrapped actions use normal Heart narration at speed 1.
  Their parts join in order into one clip.
  This includes fixed fallback and sleeping replies.
  Gifts, court and unsolicited chat stay text-only.
  Speech reads the final checked answer, removes formatting, links and code, and resolves mentions to names.
  One speech request runs at a time, with at most three waiting.
  When speech is busy, unavailable or forbidden, the text stays.
  The bot does not keep local audio.
  Discord keeps posted clips under its normal message rules.
  The bot needs View Channel, Send Messages, Attach Files and Send Voice Messages, plus Send Messages in Threads for threads.
  It never changes permissions.

- `?capys`: meet five fictional capybara characters and choose one with a button.
  - Grandpa: a peace-loving elder who secretly treasures odd gifts. Silver whiskers, spectacles and an orange on his head.
  - Pip: an earnest young male inventor who overengineers harmless solutions. Brass goggles and a blue work apron.
  - Mabel: an observant young female collector of small treasures. Green scarf and patchwork satchel.
  - Pebble: a curious baby who squeaks, sniffs and gently investigates things. Oversized paws and a yellow bib.
  - Karen: a dramatic standards inspector who demands better service on people's behalf. Purple visor and red clipboard.
  Each has a different text style, drawing style and compatible Kokoro voice profile.
  Every `?ask` card names the speaker, including Grandpa.
  Choose one with `?ask Pip, hello`, `?ask can I talk to Mabel?`, or `?ask switch to Grandpa`.
  Clear descriptive aliases such as `baby capy` and `young female capybara` also work.
  A fresh unnamed `?ask` still chooses randomly with equal odds. Replies keep that character,
  including after drawings or service-error notices. Explicit requests override the inherited choice.
  Quoted, negated, ambiguous and incidental mentions do not change characters.
  The saved keys remain `old_man`, `young_male`, `young_female`, `baby` and `karen`.
  Server continuity survives restarts through `ask_turns`. Direct-message continuity is
  limited to a 128-entry in-memory cache and receives no server memory or project context.
  The baby retains its squeak-only voice. For real distress its narrator action says a plain, kind sentence.
  Karen's outrage targets bad service, faulty objects and unfair rules, not the person asking for help.
  Chat, dreams, the diary, gifts and court remain Grandpa's surfaces.

- `?capyproject start Pip`: opt into a small fictional project for one character in this server.
  Each character has a fixed project, such as Grandpa's quiet nook or Mabel's tiny museum.
  Three distinct milestones connect existing features: give a gift, grant the shared wish,
  and contribute to a saved shared museum scene.
  A scene credits both contributors, without showing one member's private project to another.
  Each milestone counts once. Three milestones complete the project, and completion does not auto-reset.
  Use `?capyproject status Pip`, `finish Pip`, `stop Pip`, or `restart Pip`.
  Finish and stop work at any stage. Only an explicit restart clears old progress.
  State belongs to the member, server and character. Giving gifts never starts a project.
  Projects have no timer, penalty, guilt, automatic reminder or extra game reward.

- Voice: capy writes in lowercase.
  Capy is a very old capybara: tired, slow and a bit cranky.
  Its knees ache and it would rather nap in the hot spring with an orange on its head.
  It grumbles about noise, stairs, being woken up and the modern world, but never about the person it talks to.
  Under the grumbling it is kind and still helps.
  It adds short roleplay actions in asterisks, for example *groans and sinks back into the hot spring*, and uses no internet slang.
  The humour is deadpan: flat, weary and understated lines about absurd or terrible events.
  At critical moments capy is fully deadpan, with no actions or emoji (still lowercase).
  These moments are a faint and its last words and a `GUILTY DEATH PENALTY` verdict.
  Karen can be dramatically angry at situations, but does not insult the person asking for help.
  The bot lowercases model text, but keeps words in capitals (`GUILTY`, `HP`), code, mentions and links.
  For each short model line, the bot gives the model 2 or 3 real facts.
  Each model feature has fixed fallback lines in `friendbot/messages.py` for when the model is down.
  `?help`, syntax and error lines and the tables stay plain.

### Capy pet (one per server)

- A new capy is level 15 (13 XP) and has 100 HP.
  Max HP is `max(300, XP needed for the level)`, so level 99 has 67,296 max HP and level 110 has 200,000.
  HP stays from 1 to the max HP of the level while capy is awake.
  Capy loses `ceil(max HP / 6)` HP for each full 10 minutes, but hunger stops at `ceil(20% of max HP)`.
  Hunger never raises an HP value that is already lower, and it never makes capy faint.
  Decay also occurs while the bot is offline (the bot calculates it when it reads the capy).
- Scale: gift, play, mood and wake values below are for max HP 300.
  The bot multiplies them by `max HP / 300` (×666.67 at level 110).
  XP does not scale.
- Faint: only a gift can make capy faint, and only rarely.
  A gift whose final HP change is negative (before the 1 HP floor) gets a separate 1% roll.
  A gift that gains or changes nothing never rolls.
  A server has at most one faint each 6 hours, counted from the faint and kept in SQLite across restarts.
  A gift that rolls a faint makes capy sleep for 60 seconds.
  The channel sees a faint message that names the friend who gave the gift, and that friend gets 1 capy kill in this server.
  While capy sleeps, `?givecapy` and `?play` show the latest dream (see Dreams) and change nothing, and capy does not beg.
  `?ask` still answers the message, and `?ask dream` shows the dream.
  The next of those commands after 60 seconds wakes capy at once with full HP.
  The bot calculates this on read, including after a restart, without a wait for the 5-minute loop.
  The level and XP stay.
  On the upgrade to these rules the bot clears any sleep that is still running, once, and keeps the faint record.
- Last words: the faint message adds one deadpan last line about the gift from the model.
  The facts are the gift text and the name of the giver.
- Hunger: the 10-minute hunger ticks stay, but they stop at the floor and never faint capy.
  Old neglect faint records stay in SQLite and the bot posts no more neglect, wake-blame or grudge messages.
  The bot starts no grudge and tells the model nothing about one.
- Dreams: while capy sleeps after a faint, capy dreams.
  The dream comes at the faint.
  A dream is 1 to 3 outrageous and absurd sentences from the model at temperature 1.2.
  The facts are events from that server on that day and up to 3 random museum gifts.
  The prompt asks capy to turn one or two group events into a dream and keep the people and gifts recognizable.
  They also include the friend who made capy faint.
  Dream text goes through goosemarklint.
  When the model is down or its reply is bad, capy uses a fixed dream line.
  The latest dream of each server is in SQLite, so a restart does not make an extra dream.
  While capy sleeps, `?ask dream`, `?givecapy` and `?play` reply with the latest dream and the minutes left.
  Other `?ask` messages still receive a direct answer.
  The reply is one message that the bot edits 2 to 3 times, each 1 s, and the dream builds up.
  These replies make no model call.
  After capy wakes up, the bot does not show the dreams of that sleep.
- `?givecapy <gift>`: give capy a gift (1-100 characters, no limit on count).
  The local model gives a funniness score from 0 to 10, a real-food flag, a wish match and a short reaction that names the gift.
  The bot then draws the HP.
  A 12% chance gives a deep loss of `−100 × Pareto(4)`.
  A `49% − 1.5% × score` chance gives a small loss of −1 to −30.
  Other gifts give +22 to +50.
  Real food adds +5, and a wish match doubles a positive gift.
  Each gift gives −300 to +50 HP before the cap.
  The bot caps each loss at `floor(10% of max HP)` (30 HP at max HP 300).
  A loss never takes capy below 1 HP.
  Each gift also gives XP equal to its score (0 to 10), even when it loses HP.
  The reply shows the reaction first and the HP, level and XP lines after it.
  A normal gift reply keeps the Give, Wish and Museum buttons without repeating combo or scene invitations.
  When the model is down or the bot cannot read its reply twice, the score is 5.
  The reaction is one fixed line that names the gift.
- Combo: in each server, a gift from a different friend within 2 minutes of the last gift moves the combo one step.
  The steps are ×1.5, then ×2, then ×3 (the combo stays at ×3).
  A gift after more than 2 minutes, or from the same friend as the last gift, starts a new chain at ×1.
  The combo multiplies only a gain.
  A loss stays as it is.
  It does not change XP.
  Each step on a gain shows a louder shout.
  While capy sleeps, the combo does not change.
  The combo state is in SQLite, so a restart keeps it.
- Begging: when capy HP is less than 20% of max HP, capy begs for food in the channel of the last gift.
  A loop checks each 5 minutes.
  The first beg comes when the loop first sees the low HP.
  The next begs come after 1 h, 2 h, 4 h and 8 h, and then each 8 h.
  A gift or game that brings HP to 20% or more, or a faint, resets the wait.
  Hunger stops at 20% of max HP (rounded up), so hunger alone ends the begging.
  The beg is a random fixed line with the HP bar.
  The beg state is in SQLite, so a restart does not send a duplicate beg.
  When the bot cannot send to the channel, it skips that beg.
- `?museum`: the 10 funniest gifts in this server, by the funniness score of the model.
  A tie goes to the higher HP change, then to the earlier gift.
  Each row shows the rank, gift, giver, score and date.
  Gifts from before this feature have no stored score and are not in the museum.
  When two different friends give consecutive gifts within 24 hours, capy makes a shared scene from both gifts.
  Capy replies with a fixed scene line before it asks the model to write the scene.
  The model then writes a short scene from those gifts and updates the same reply.
  When the model cannot, the fixed line stays.
  The museum shows the 10 most recent scenes with their scene numbers and contributors.
  Use the Remix button or `?remix <scene number> <gift>` to give a new gift inspired by a scene.
  Each scene shows its most recent remix and its short continuation.
  A remix gives the model the earlier scene gifts and scene text as context for the new scene.
  A new scene has a Remix button that already selects that scene.
  In the museum, choose Remix this scene on a scene page to add a gift without a number.
  This scene window is separate from the 2-minute HP combo.
  Scenes use stored gift records in the same server and do not send notifications.
- `?wants`: the current wish of capy.
  A gift that matches the wish gets the bonus.
  Then the model makes the next wish using that member’s previous gift in this server, or their current gift if there is no previous gift.
  The wish includes their display name as inspiration, for example "a spoon that remembers the sea inspired by Sam".
  The gift prompt tells the judge that any friend can fulfil it and that the name is only inspiration.
  A wish has at most 60 characters.
  When the model is down, or its wish is too long or the same, capy picks a different wish from the fixed list.
- Diary: once each day in each server, capy posts one diary entry of at most 3 sentences in the channel of the last gift.
  The time is random, from 10:00 to 22:00 local time.
  The facts are the events of that day: gifts with the names of the givers, faints and killers, court verdicts.
  Capy skips a day with no events.
  The events and the diary time are in SQLite, so a restart does not post twice or skip the day.
  The 5-minute capy loop sends the diary.
- Chat answers: capy answers a normal message in a server channel with a 37% chance, at most once each 15 minutes in each server.
  Commands and bot messages get no answer.
  Capy answers only when the model is free (it does not wait in the queue).
  The answer is one short weary, deadpan sentence as a Discord reply.
  Common clear stop and goodbye messages do not get an unsolicited reply.
  If the model is unavailable, capy does not reply.
  It does not change HP or XP.
  The 15-minute wait is in memory and starts again after a restart.
- `?play`: a random short game: fetch (type `fetch` in 8 s), a riddle (30 s), or guess the number from 1 to 10 (3 tries).
  A win gives +10 HP, a loss −3 HP.
  A game gives no XP and cannot make capy faint (HP stays at 1 or more).
- `?capy`: HP bar, level, XP and the XP to the next level, mood, wish, and favourite and worst gift.
  It shows the sleep time left when capy fainted.
  It lists the top 5 feeders by total gift HP and the top 5 killers by capy kills.
- Mood: the HP sets the base (miserable, grumpy, okay, happy, joyful, ecstatic).
  The total HP of the last 3 gifts and games moves it 1 step up (+30 or more) or down (−5 or less).
- Level: from the XP total in SQLite, on the real OSRS XP table scaled so level 110 needs 200,000 XP.
  Level L needs `ceil(xp(L) × 200000 / xp(110))` XP, where `xp(L) = floor(Σ_{n=1}^{L−1} floor(n + 300 × 2^(n/7)) / 4)` and `xp(110) = 38,737,661`.
  Level 15 needs 13 XP, level 99 needs 67,296 and level 110 needs 200,000.
  The level cap is 110.
  The level sets the max HP and the scale.
  The name uses one adjective for each 1 bit in the binary level number (level 5 = 101 = **Chonky Chill Capy**).
  The bot announces a level up in the channel of the gift.

### Retired features and existing-data upgrade

Duels, CSD wallets, salary, emoji trading, shorts, IPOs, Kalshi simulations and the bot no longer offers server prediction markets.
No replacement currency, payout or compensation exists.
The bot no longer suggests court cases after faints.
Historical diary/news and existing Discord messages stay unchanged.

Existing databases containing retired tables deliberately refuse startup until an approved offline migration completes.
See [the cutover runbook](docs/economy-retirement.md) for private backup, isolated restoration, table deletion and automatic expiry seven days after successful deployment.

## Message style (ASD-STE100)

- Every fixed message is in `friendbot/messages.py`.
  `tests/test_messages.py` runs [goosemarklint](https://github.com/yujieteo/goosemarklint) on all of them and fails on an error or when the binary is missing.
- Text from the model goes through goosemarklint.
  This includes `?ask` replies, court explanations, gift reactions, last words, wishes, diary entries, chat answers, dreams and aura lines.
  Only the Markdown rules for broken headings, links, emphasis and tables (`MARKDOWN_RULES` in `friendbot/lint.py`) count.
  The STE and LLM rules do not apply to the capy voice.
  On a Markdown error the bot asks the model once more with the findings and sends the version with fewer errors.
  Warnings do not start a retry.
  When the binary is missing or fails, the bot sends the first reply and logs it.
- The binary comes from `nix develop`.
  Set `GOOSEMARKLINT` to its path for the service (default: `goosemarklint` on `PATH`).
- `lint/.goosemarklint` holds the allowed words.
  `friendbot/lint.py` ignores the document rules (`MD*`, bold labels, heading emoji) that do not fit a Discord message.
- The bot limits replies from the model to Discord Markdown.
  `friendbot/discord_md.py` turns tables into lists and removes HTML, images, horizontal rules and footnotes.

## Kokoro speech runtime

[Shared desktop CPU worker](docs/kokoro-worker.md) documents the isolated installation, persistent synthesis protocol and measured cold/warm timings.
The bot uses this runtime for the spoken `?ask` answers described under Commands.

## Setup notes

- Enable the **Message Content Intent** and the **Server Members Intent** in the developer portal: Bot, Privileged Gateway Intents.
- The bot stores data in SQLite at `DISCORD_BOT_DB` (default `~/.local/share/discord-bot/bot.db`, created on first start, outside the repository).
- Layout: `bot.py` is the entry point.
  `friendbot/` has one module per feature plus `storage.py`.
  Tests are in `tests/`.
