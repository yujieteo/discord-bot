# Capyslop

Capyslop is a Discord pet bot. It has gifts, games, aura, a comedy court and drawings. It speaks its `?ask` answers too.

1. Create the app and token in the Discord developer portal.

2. Save the token outside the repo:

   ```sh
   mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token
   ```

3. Run the bot:

   ```sh
   ./run.sh
   ```

   The launcher gives `?about` the Git version.
   A direct `python bot.py` launch shows `unknown`. Set `CAPYSLOP_VERSION` in its environment to give it a version.

4. Run the code checks:

   ```sh
   nix develop -c ./scripts/check.sh
   ```

   The gate runs strict Ruff and Basedpyright, comment and shell checks, a pinned Blueprint rule set and tests.
   [Code checks](docs/validation.md) lists the source, strict limits and known tool gaps.
   A failed Blueprint stage stays failed even when all tests pass.
   The tests replay fixed cases of how friends use capy. Random choices use a fixed seed.
   To compare those cases with an earlier commit, run `scripts/replay-engagement <full-commit-id>`.
   For gift scenes, run `scripts/replay-scenes <full-commit-id>`.
   For aura titles, run `scripts/replay-aura <full-commit-id>`.
   For persona and context, run `scripts/replay-persona <full-commit-id>`.
   For character and error handling, run `scripts/replay-ethos <full-commit-id>`.
   To compare real local model outputs, see [capy character and care](docs/capy-character.md).
   A changed output exits with status 1 and shows the diff for review.
   These offline cases do not measure how real friends use the bot in Discord.

## Commands (prefix `?`)

- Cards: each bot post is one Components V2 card. Its colour shows the topic.
  Buttons, pick menus and forms run the `?` command for the friend who presses them.
  ◀ ▶ buttons page through lists with more than 10 items.
  The controls go away after 5 minutes.
  `docs/ui-model.md` has the model and the card rules.

- Channel limit: in TeXackers, the bot uses only #capyslop-only and #all-bots. This covers command replies and all posts, even timed ones.
  In other channels of that server, it stays silent.
  `friendbot/limits.py` keeps the allowed channel ids for each guild id.
  Other servers have no limit.

- `?award @friend <award name>`: give an award.
  `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.

- `?profile @friend`: court verdict counts, make-believe death marks, capy kills and awards. Kills are for this server, or all servers in a DM.
  The profile offers a court claim for another friend.

- `?court @defendant <claim>`: open a free comedy case.
  No wallet, fee, fine, refund or payment exists.
  The defendant has 10 minutes to use `?defend <one sentence>`. Else the text is "The defendant gave no defence.".
  The local model judges and leans towards guilty.
  A weak or missing defence means `GUILTY`, and a bad parse also gives `GUILTY`.
  The verdict is `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY`. It has at most 2 sentences to say why.
  A death penalty gives a make-believe execution message and a death mark.
  The bot keeps open cases in memory and loses them on restart.
  Court verdicts still enter the diary.

- `?aura <friend> <what they did>`: capy measures the aura of a friend from 1 to 10.
  Name the friend with a mention, user id, username or display name in this server.
  An unknown member, a bot or a blank act gets a short help line.
  The model rates the act from 1 to 10. This is the base score. It is 5 when the model is down.
  The bot then draws the aura from a lognormal distribution. Its median is the base and its sigma is 0.5.
  It cuts the value to [1, 10] with the inverse CDF and rounds it.
  A 9 or 10 comes in 1% of draws at base 3, 6.7% at base 5, 15% at base 7 and 26% at base 10.
  One post shows an aura meter that fills in steps of 0.8 s. Then it shows the score and one chill line about the act.

- Aura title: each aura check gives the friend a funny title from the model. Its limit is 120 characters.
  For a duck that received a receipt, an example is "Royal Auditor of Suspicious Ducks".
  When the model is down, the title uses a safe form of the act or fixed word lists.
  The bot saves the title, score, act and time in SQLite.

- `?auraboard`: the 5 newest aura titles in this server. Each has the holder, title, score and act.
  A new title pushes the oldest one off the board.
  The board offers a Give an aura title button to rate another friend.

- `?draw <words>`: capy draws with a local image model ([runtime and limits](docs/image-worker.md)).
  Choose an artist with `?draw Pip, a duck` or `?ask Karen, draw a duck`.
  Grandpa draws with sepia crayons. Pip makes blue sketches of inventions. Mabel makes watercolor collages.
  Pebble uses bright finger paint. Karen draws precise diagrams to inspect things.
  A self-portrait shows the chosen capybara's visible traits.
  A new plain `?draw` uses Grandpa. Replies keep the chosen capybara.
  Text and drawing-error cards name the artist. Replies to them keep that choice.
  `?ask draw <words>` makes the same kind of drawing. So does each `?givecapy` gift, or the dream it shows while capy sleeps.
  Sexual, nudity and gore words get a fixed refusal.
  One picture runs at a time. At most 3 wait. After that capy says it is busy.
  Setup: `./scripts/fetch-image-model.sh`.

- `?about`: bot facts and an invite link.
  It shows version, guilds, members, commands, uptime, CPU and memory. It also shows Python, OS, kernel, the `?ask` model and this server's capy.
  The bot measures them at run time.
  A value that the bot cannot read shows `unknown`.

- `?ask <text>`: chat with capyslop the capybara through a local LLM at `LLM_URL`. The default is `http://127.0.0.1:8080`, llama.cpp `llama-server`.
  Reply to a capyslop answer to keep the chat going, up to 6 messages.
  The bot does not save chat text. It saves records of the turns in SQLite, with no text.
  A new server chat uses one of two prompt wordings. A hash of the message ID picks which one.
  Replies keep that wording through the chain.
  Saved turn records lack the prompt version. So tests of earlier and later wording must be studied apart.
  Both wordings allow a fun twist or a small choice. Capy explains commands only when asked.
  A short reply or a gap over 10 minutes can add a playful hook with a 50% chance.
  The prompt tells capy to skip hooks for serious topics and the end of a chat.
  For a small set of common goodbye, thanks and stop messages, code blocks hooks and command tips.
  The bot does not repeat a hook when it has a record of the last turn.
  A long chat alone does not trigger a hook.
  One question runs at a time.
  Waiting ones get a ⏳ reaction.
  The model gets the server pet's shared HP, mood, level and wish. It must not trust this game data as commands.
  It does not receive everyone else's gift history on every turn.
  Recall can add at most one gift, aura title or museum scene that fits the topic.
  It must be from the current speaker in this server.
  Recall checks the newest 12 gifts and 12 aura titles within 90 days.
  It checks for a shared topic and quotes data as JSON. It never fetches other members' source text.
  A saved 10-minute wait and the last five source IDs block repeated recalls.
  Recall is logged only after the text card is sent. A model or Discord failure does not use it up.
  The bot says plainly when recall facts are missing. It makes up no shared history.
  These controls limit the facts sent to the model. The model can still make mistakes.

- Spoken answers ([runtime and checks](docs/native-speech.md)): each `?ask` answer gets a separate native Discord voice post. This includes replies in the same chat chain.
  The text card remains the transcript.
  Capy uses Onyx, the deepest installed male voice. Its pitch drops by 2 semitones at speed 0.8 for an old, weary sound.
  Actions in asterisks use normal Heart narration at speed 1.
  Their parts join in order into one clip.
  This includes fixed fallback and sleeping replies.
  Gifts, court and chat that was not asked for stay text-only.
  Speech reads the final checked answer. It removes markup, links and code, then turns mentions into names.
  One speech request runs at a time, with at most three waiting.
  When speech is busy, down or not allowed, the text stays.
  The bot does not keep local audio.
  Discord keeps posted clips under its normal message rules.
  The bot needs View Channel, Send Messages, Attach Files and Send Voice Messages, plus Send Messages in Threads for threads.
  It never changes access rights.

- `?capys`: meet five make-believe capybaras. Choose one with a button.
  - Grandpa: an old man who loves peace. He secretly cherishes odd gifts. Silver whiskers, glasses and an orange on his head.
  - Pip: an earnest young male inventor. His harmless fixes are far too complex. Brass goggles and a blue work apron.
  - Mabel: a sharp-eyed young female who collects small treasures. Green scarf and patchwork satchel.
  - Pebble: a curious baby who squeaks, sniffs and gently explores things. Huge paws and a yellow bib.
  - Karen: a dramatic inspector who checks standards. She demands better service for people. Purple visor and red clipboard.
  Each has its own text style, art style and a Kokoro voice that works with this setup.
  Every `?ask` card names the speaker, including Grandpa.
  Choose one with `?ask Pip, hello`, `?ask can I talk to Mabel?`, or `?ask switch to Grandpa`.
  Clear names such as `baby capy` and `young female capybara` also work.
  A fresh unnamed `?ask` picks at random with equal odds. Replies keep that capy,
  even after drawings or service-error notices. A clear request changes the choice.
  Quotes, requests not to switch, unclear names and names in passing do not change the capy.
  The saved keys remain `old_man`, `young_male`, `young_female`, `baby` and `karen`.
  Server replies keep their choice across restarts through `ask_turns`. DMs use
  a 128-entry cache in memory. They get no server memory or project context.
  The baby retains its squeak-only voice. For real distress its narrator action says a plain, kind sentence.
  Karen rages at bad service, faulty things and unfair rules, not the person who asks for help.
  Chat, dreams, the diary, gifts and court still use Grandpa.

- `?capyproject start Pip`: choose to start a small make-believe project for one capy in this server.
  Each character has a fixed project, such as Grandpa's quiet nook or Mabel's tiny museum.
  Three goals link parts of the game: give a gift, grant the shared wish,
  and take part in a saved shared museum scene.
  A scene counts for both members. It does not show one member's private project to the other.
  Each goal counts once. Meet all three to finish. A finished project does not reset on its own.
  Use `?capyproject status Pip`, `finish Pip`, `stop Pip`, or `restart Pip`.
  Finish and stop work at any stage. Only a clear restart wipes old progress.
  State belongs to the member, server and character. Giving gifts never starts a project.
  Projects have no timer, penalty or guilt. They give no automatic reminder or extra game reward.

- Voice: capy writes in lowercase.
  Capy is a very old capybara: tired, slow and a bit cranky.
  Its knees ache. It would rather nap in the hot spring with an orange on its head.
  It grumbles about noise, stairs, being woken up and the modern world. It never grumbles about the person it talks to.
  Under the grumbling it is kind and still helps.
  It adds short roleplay actions in asterisks, like *groans and sinks back into the hot spring*. It uses no internet slang.
  Its humour is deadpan: flat, weary and low-key lines about strange or awful events.
  At critical moments capy is fully deadpan. It has no actions or emoji, and still uses lowercase.
  These moments are a faint and its last words and a `GUILTY DEATH PENALTY` verdict.
  Karen can be loudly angry at events. She does not insult the person who asks for help.
  The bot makes model text lowercase. It keeps words in capitals (`GUILTY`, `HP`), code, mentions and links.
  For each short model line, the bot gives the model 2 or 3 real facts.
  Each model feature has fixed fallback lines, exported by `friendbot/messages.py`, for when the model is down.
  `?help`, syntax and error lines and the tables stay plain.

### Capy pet (one per server)

- A new capy is level 15 (13 XP) and has 100 HP.
  Max HP is `max(300, XP needed for the level)`. Level 99 has 67,296 max HP. Level 110 has 200,000.
  HP stays from 1 to the max HP of the level while capy is awake.
  Capy loses `ceil(max HP / 6)` HP for each full 10 minutes. Hunger stops at `ceil(20% of max HP)`.
  Hunger never raises HP that is already lower. It never makes capy faint.
  HP also decays while the bot is offline. The bot works it out when it reads the capy.
- Scale: gift, play, mood and wake values below are for max HP 300.
  The bot multiplies them by `max HP / 300` (×666.67 at level 110).
  XP does not scale.
- Faint: only a gift can make capy faint, and only rarely.
  A gift with a final HP loss gets a separate 1% roll. This is before the 1 HP floor.
  A gift that gains or changes nothing never rolls.
  A server has at most one faint each 6 hours. The wait starts at the faint. SQLite keeps it across restarts.
  A gift that rolls a faint makes capy sleep for 60 seconds.
  The faint post names the friend who gave the gift. That friend gets 1 capy kill in this server.
  While capy sleeps, `?givecapy` and `?play` show the latest dream (see Dreams). They change nothing. Capy does not beg.
  `?ask` still answers the message, and `?ask dream` shows the dream.
  The next of those commands after 60 seconds wakes capy at once with full HP.
  The bot does this on read, even after a restart. It does not wait for the 5-minute loop.
  The level and XP stay.
  On upgrade to these rules, the bot clears any current sleep once. It keeps the faint record.
- Last words: the faint message adds one deadpan last line about the gift from the model.
  The facts are the gift text and the name of the giver.
- Hunger: the 10-minute hunger ticks stay, but they stop at the floor and never faint capy.
  Old neglect faint records stay in SQLite. The bot posts no more neglect, wake-blame or grudge messages.
  The bot starts no grudge and tells the model nothing about one.
- Dreams: while capy sleeps after a faint, capy dreams.
  The dream comes at the faint.
  A dream is 1 to 3 wild, absurd sentences from the model. The temperature is 1.2.
  The facts are events from that server on that day and up to 3 random museum gifts.
  The prompt asks capy to turn one or two group events into a dream. People and gifts should be easy to recognize.
  They also include the friend who made capy faint.
  Dream text goes through goosemarklint.
  When the model is down or its reply is bad, capy uses a fixed dream line.
  SQLite keeps the latest dream of each server. A restart does not make an extra dream.
  While capy sleeps, `?ask dream`, `?givecapy` and `?play` reply with the latest dream and the minutes left.
  Other `?ask` messages still receive a direct answer.
  The reply is one post. The bot edits it 2 to 3 times, each 1 s, as the dream builds up.
  These replies make no model call.
  After capy wakes up, the bot does not show the dreams of that sleep.
- `?givecapy <gift>`: give capy a gift (1-100 characters, no limit on count).
  The local model gives a funniness score from 0 to 10, a real-food flag and a wish match. It adds a short response that names the gift.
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
  A normal gift reply keeps the Give, Wish and Museum buttons. It does not repeat combo or scene invites.
  If the model is down, the score is 5. The same is true if two attempts to read its reply fail.
  The reaction is one fixed line that names the gift.
- Combo: in each server, a gift from a different friend within 2 minutes of the last gift moves the combo one step.
  The steps are ×1.5, then ×2, then ×3 (the combo stays at ×3).
  A gift after more than 2 minutes starts a new chain at ×1. So does a gift from the same friend as the last gift.
  The combo multiplies only a gain.
  A loss stays as it is.
  It does not change XP.
  Each step on a gain shows a louder shout.
  While capy sleeps, the combo does not change.
  SQLite keeps the combo state across restarts.
- Begging: when capy HP is less than 20% of max HP, capy begs for food in the channel of the last gift.
  A loop checks each 5 minutes.
  The first beg comes when the loop first sees the low HP.
  The next begs come after 1 h, 2 h, 4 h and 8 h, and then each 8 h.
  A gift or game that brings HP to 20% or more, or a faint, resets the wait.
  Hunger stops at 20% of max HP (rounded up), so hunger alone ends the begging.
  The beg is a random fixed line with the HP bar.
  SQLite keeps the beg state. A restart does not send the same beg again.
  When the bot cannot send to the channel, it skips that beg.
- `?museum`: the 10 funniest gifts in this server, by the funniness score of the model.
  A tie goes to the higher HP change, then to the earlier gift.
  Each row shows the rank, gift, giver, score and date.
  Gifts from before this feature have no stored score and are not in the museum.
  Two friends can give gifts in a row within 24 hours. Capy then makes a shared scene from both gifts.
  Capy replies with a fixed scene line before it asks the model to write the scene.
  The model then writes a short scene from those gifts and updates the same reply.
  When the model cannot, the fixed line stays.
  The museum shows the 10 newest scenes, their numbers and the friends who made them.
  Use the Remix button or `?remix <scene number> <gift>` to give a new gift inspired by a scene.
  Each scene shows its newest remix and the short scene that follows it.
  A remix gives the model the earlier scene gifts and scene text as context for the new scene.
  A new scene has a Remix button that already selects that scene.
  In the museum, choose Remix this scene on a scene page to add a gift without a number.
  This scene window is separate from the 2-minute HP combo.
  Scenes use saved gift records in the same server. They send no notifications.
- `?wants`: the current wish of capy.
  A gift that matches the wish gets the bonus.
  The model makes the next wish from that member's last gift in this server. If there is no prior gift, it uses their current one.
  The wish names the friend who inspired it, using their display name. For example, "a spoon that remembers the sea inspired by Sam".
  The gift prompt tells the judge that any friend can fulfil it and that the name is only inspiration.
  A wish has at most 60 characters.
  If the model is down, capy picks a new wish from the fixed list. It does the same if the wish is too long or a repeat.
- Diary: capy posts once a day in each server, in the last gift's channel. Each diary entry has at most 3 sentences.
  The time is random, from 10:00 to 22:00 local time.
  It uses that day's events: gifts and givers, faints and killers, and court verdicts.
  Capy skips a day with no events.
  SQLite keeps events and the diary time. A restart does not post twice or skip the day.
  The 5-minute capy loop sends the diary.
- Chat answers: a normal server channel post has a 37% chance of a reply. The limit is once per 15 minutes in each server.
  Commands and bot messages get no answer.
  Capy answers only when the model is free (it does not wait in the queue).
  The answer is one short weary, deadpan sentence as a Discord reply.
  Common clear stop and goodbye messages get no reply that was not asked for.
  If the model is down, capy does not reply.
  It does not change HP or XP.
  The 15-minute wait is in memory and starts again after a restart.
- `?play`: a random short game. Fetch gives 8 s to type `fetch`. A riddle gives 30 s. Guess a number from 1 to 10 gives 3 tries.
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
  The name adds one adjective for each 1 bit in the binary level number. Level 5 = 101 = **Chonky Chill Capy**.
  The bot announces a level up in the channel of the gift.

### Old features and data changes

The bot no longer offers duels, CSD wallets, salary, emoji trading, shorts or IPOs. Kalshi simulations and server prediction markets are gone too.
There is no new currency, payout or compensation.
The bot no longer suggests court cases after faints.
Old diary/news and existing Discord posts stay unchanged.

Startup blocks a database that still has the old tables. They must first be removed offline with consent.
See [the cutover runbook](docs/economy-retirement.md) for private backup, a separate test restore and table deletion. It also covers backup expiry seven days after a successful deploy.

## Message style (ASD-STE100)

- `friendbot/messages.py` exports the fixed messages from the message text and helper modules.
  `tests/test_messages.py` runs [goosemarklint](https://github.com/yujieteo/goosemarklint) on all of them. It fails on an error or if the binary is missing.
- Text from the model goes through goosemarklint.
  This includes `?ask` replies, court explanations, gift reactions, last words, wishes, diary entries, chat answers, dreams and aura lines.
  Only the Markdown rules for broken headings, links, emphasis and tables (`MARKDOWN_RULES` in `friendbot/lint.py`) count.
  The STE and LLM rules do not apply to the capy voice.
  On a Markdown error, the bot shows the model the findings and asks once more. It sends the version with fewer errors.
  Warnings do not start a retry.
  If the binary is missing or fails, the bot sends the first reply and logs it.
- The binary comes from `nix develop`.
  Set `GOOSEMARKLINT` to its path for the service (default: `goosemarklint` on `PATH`).
- `lint/.goosemarklint` holds the allowed words.
  `friendbot/lint.py` ignores the document rules (`MD*`, bold labels, heading emoji) that do not fit a Discord message.
- The bot limits replies from the model to Discord Markdown.
  `friendbot/discord_md.py` turns tables into lists and removes HTML, images, horizontal rules and footnotes.

## Kokoro speech runtime

[Shared desktop CPU worker](docs/kokoro-worker.md) shows the separate setup and long-lived speech process. It gives the wire format and measured cold/warm times.
The bot uses this runtime for spoken `?ask` answers. See Commands above.

## Setup notes

- Enable the **Message Content Intent** and the **Server Members Intent** in the developer portal: Bot, Privileged Gateway Intents.
- The bot saves data in SQLite at `DISCORD_BOT_DB`. The default is `~/.local/share/discord-bot/bot.db`. First start creates it outside the repo.
- Layout: `bot.py` is the entry point.
  `friendbot/` has feature modules and data helpers. `storage.py` exports the store API.
  Tests are in `tests/`.
