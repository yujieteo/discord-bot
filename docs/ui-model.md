# Capyslop UI model

This file is the conceptual model of the bot (concept-ui Phase 1), the object-action matrix (Phase 2), and the Discord mapping (Phase 3).
The code, this file and the bot text use the same names.

## Posture

The bot is a **transient** app.
A friend types one command or presses one button, reads one card, and goes back to the chat.
Thus each card is short, and the controls on a card use no more than 3 rows.

## Phase 1: Concepts

| Concept | Purpose | State | Actions | Operational principle |
| --- | --- | --- | --- | --- |
| Capy | Keep a shared pet alive. | HP, level, XP, mood, wish, sleep time | give, play, wake, faint | After friends give gifts, capy gets HP and XP. After nobody gives, capy begs, then faints. |
| Gift | Feed capy and score the gift. | text, giver, HP change, score, time | give | After you give a gift, the judge scores it and capy HP changes. |
| Game | A short game with capy. | game kind, answer, tries | play, answer | After you play and win, capy gets HP. |
| Museum | Keep the funniest gifts. | the 10 top gifts | view | After a gift gets a high score, it shows in the museum. |
| Wallet | Hold the play CSD of a friend. | cash, salary time | view | After each hour, the wallet gets a salary. |
| Stock | Trade a server emoji or the index. | price, shares of each friend | buy, sell | After friends use an emoji, its price rises, and holders get the value. |
| Short | Bet that a stock falls. | count, collateral | short, cover | After the price falls, cover returns more collateral. |
| IPO | Sell the first shares of a new emoji. | bids, end time | bid | After the hour ends, the highest bids get the shares. |
| Kalshi bet | Bet CSD on a real Kalshi market. | ticker, side, count, price | search, bet | After the market settles, the winners get 1 CSD for each contract. |
| Server market | Bet CSD on a question from a friend. | question, close time, yes and no pool | propose, trade, give evidence | After the market closes, the court rules and the winners get paid. |
| Case | Settle a claim between friends. | accuser, defendant, claim, defence, verdict | sue, defend | After the defendant answers, the judge gives a verdict and the loser pays. |
| Duel | Fight a friend for a record. | HP of each side, rivalry | duel | After the duel ends, the winner gets a win in the record. |
| Aura | Score what a friend did. | score, title | measure | After a score of 9 or 10, the friend gets a title on the aura board. |
| Award | Give a friend a named award. | name, sender, day | award, unaward | After you give an award, it shows on the profile of the friend. |
| Profile | Show the record of one friend. | duels, rivalries, verdicts, kills, awards | view | After you open a profile, you can duel, sue or see the portfolio of that friend. |
| Help | Teach the commands. | topics and command text | view | After you pick a topic, you see the full help for its commands. |
| Card | Show one object or one result. | pages, current page, actions, open or closed | turn page, press action, time out | After you press an action, the bot runs the command for you and replies to the card. |

### Objects (ORCA)

| Object | Relationships | Calls-to-action (frequency) | Attributes |
| --- | --- | --- | --- |
| Capy card | 1 capy for each server, many gifts | give (many times a day), play (some times a day), wish (some times a day), museum (rarely) | HP bar, level, XP, mood, wish, top feeders, top killers |
| Beg post | 1 capy | give (some times a day) | line, HP bar |
| Museum card | 10 gifts | give (rarely) | rank, gift, giver, score, day |
| Portfolio card | 1 friend, many stocks, shorts, bets | buy, sell (many times a day), short, cover, bets (some times a day), next page (rarely) | items, cash, stocks, shorts, bids, bets, net worth, profit |
| Market card | many stocks, 3 richest friends | buy, sell (many times a day), portfolio, Forbes (some times a day) | index chart, top movers, pumps, rug pulls, richest |
| Forbes card | 100 friends | next page (some times a day) | rank, friend, net worth |
| IPO post | 1 emoji | bid (rarely) | emoji, shares, minutes |
| Kalshi list | up to 10 markets | pick a market and bet (some times a day) | ticker, label, yes and no price |
| Bets card | 1 friend, many bets and shares | markets, portfolio (some times a day), next page (rarely) | ticker or id, side, count, price, mark |
| Server markets card | many server markets | pick a market and trade (some times a day), propose (rarely), next page (rarely) | id, question, prices, close time |
| Futures post | many server markets | markets (some times a day) | id, question, prices, close time |
| Market case post | 1 server market | evidence (rarely) | id, question |
| Court card | 1 case | defend (rarely) | claim, accuser, defendant, fee |
| Sue hint post | 1 faint, 1 killer | sue (rarely) | friend, killer |
| Profile card | 1 friend, many awards, rivalries | duel, sue, portfolio (some times a day), next page (rarely) | duels, rivalries, verdicts, death marks, kills, awards |
| Help card | 6 topics, many commands | jump to topic, next page (some times a day) | command, short text, full text |
| Error card | 1 command | help (some times a day) | error text |

### Synchronisations

- Gift give → Capy HP and XP change → Museum updates → the news line for the diary.
- Capy faint by a friend → Sue hint post → Case sue.
- Stock buy or sell → Wallet cash changes → Forbes rank changes.
- Server market close → Case for the market → Wallet payouts.
- Kalshi settle → Wallet payout → Bet result post.
- Case verdict → Wallet fine, seizure or refund → Profile verdict count.
- Duel end → Profile record and rivalry.
- Card button press → the command of that button runs for the friend who pressed it.

## Card style

Each bot message is one Components V2 card (discord.py 2.6.4, `discord.ui.LayoutView`).
Code: `friendbot/ui.py` (the card) and `friendbot/menus.py` (the buttons and forms).

| Part | Rule | Reason |
| --- | --- | --- |
| Container | One container for each card. The accent colour shows the topic: Capy brown, Market green, Bets purple, Court gold, Friends red, Other blurple. | One look for every reply. The colour tells the friend which topic the card is part of. |
| Title | `## emoji Name` only on a card that shows an object with a list (boards, profile, portfolio, court). A short result has no title, only the topic emoji at the start. | A title on each short reply makes the chat long. |
| Labels | `**Label:**` in front of a value. Lists use the marker `-` or `1.`. | The same as the text before this change, so the friends know it. |
| Secondary text | `-#` subtext for rules, notes and the page number. | The main fact is in normal text. The note does not compete with it. |
| Time | `<t:unix:R>` for a time that friends wait for, for example a close time. | "in 3 hours" is easier to read than a date. Discord shows it in the local time of each friend. |
| Mentions | Friends show as `<@id>`. Allowed mentions are none, so a card never pings. | A board with 100 names must not ping 100 friends. |
| Actions | The buttons are in the container, below the text. The main action is the blurple (primary) button. The other buttons are grey. One card has no more than one main action. | The control is on its object (concept-ui rule 5). One main action shows what to do first. |
| Pages | ◀ and ▶ buttons and `-# Page n of m` show when a list has more than 10 items or more than 3800 characters. ◀ is off on the first page and ▶ is off on the last page. | Before, the bot cut long lists at 2000 characters. Now the friend sees each item. |
| Pick menu | A select menu shows the items on the current page that you can act on, for example "Pick a market to trade". | A ticker or id is hard to type on a phone. |
| Forms | A button that needs words opens a Discord form (modal). The placeholder shows an example. | The friend does not need to remember the argument order. |
| Typed hints | The bot shows no "Use `?x`" line when a button on the same card does the same thing. Cards that tell how to use a command keep the typed form, and they get a ❔ Help button. | One fact in one place. `?help <command>` still gives the typed form. |

### Who a control acts for

A button, pick menu or form runs its `?` command as the friend who pressed it.
The bot copies the card message, sets the author to the presser, and invokes the command.
Thus a friend who presses **Buy** on the portfolio of another friend buys with their own wallet.
No control can act for the friend who opened the card.
Reason: the wallet and trade commands read `ctx.author`. A control that ran as the opener would let one friend spend the CSD of another friend.

The ◀ ▶ page buttons and the topic menu change only the view. Any friend can use them.
Reason: all friends in the channel see the same board. A lock on page buttons gives no result to a user.

### Time out

A card with controls stays live for 5 minutes. Then the bot removes the controls and keeps the text.
Reason: Discord shows "This interaction failed" for a button that has no listener. A card without controls does not show a dead button.
A bot restart also stops the listeners. The controls on old cards then fail until they time out. This is a known limit.

### Channel limit

Each control callback, form and time-out edit checks `can_post` first.
In a blocked channel a control does nothing and sends nothing.
`tests/test_limits.py` checks that each `send_message`, `edit_message` and `send_modal` call goes through the channel limit.
`tests/test_ui.py` checks that buttons, pick menus, page buttons and forms do nothing in a blocked channel.

## Phase 2: Object-action matrix

"typed" means that the friend must type a `?` command. "n/a" means that the action has no meaning for that object.

### Before the change (18 faults)

| Object | View | Main action | Other actions | Next page | Help |
| --- | --- | --- | --- | --- | --- |
| Capy card | `?capy` | give: typed (F1) | play: typed (F2) | n/a | text hint at the end |
| Beg post | posted | give: typed (F3) | n/a | n/a | text hint |
| Museum card | `?museum` | give: typed | n/a | n/a | text hint |
| Portfolio card | `?portfolio` | buy: typed (F4) | sell, short, cover: typed | none, cut at 2000 (F5) | none |
| Market card | `?market` | buy: typed (F6) | sell: typed | n/a | text hint |
| Forbes card | `?forbes` | n/a | n/a | none, only 10 of "100" (F7) | none |
| IPO post | posted | bid: typed (F8) | n/a | n/a | text hint |
| Kalshi list | `?kalshi` | bet: typed ticker (F9) | n/a | none, cut at 2000 (F10) | text hint |
| Bets card | `?bets` | n/a | n/a | none, cut at 2000 (F11) | none |
| Server markets card | `?markets` | trade: typed id (F12) | propose: typed | none, cut at 2000 | text hint |
| Market case post | posted | evidence: typed (F13) | n/a | n/a | none |
| Court card | `?court` | defend: typed (F14) | n/a | n/a | text hint |
| Sue hint post | posted | sue: typed mention (F15) | n/a | n/a | text hint |
| Profile card | `?profile` | duel: typed mention (F16) | sue, portfolio: typed | none, cut at 2000 | none |
| Help card | `?help` | n/a | n/a | none, `?help <command>` typed for each one (F17) | n/a |
| Error card | after a bad command | n/a | n/a | n/a | none (F18) |

Fault kinds: F1 to F4, F6, F8, F9 and F12 to F16 show displaced actions (the action is a typed command, not on its object).
F5, F7, F10, F11, F17 and F18 show expected empty cells.
The "Use `?x`" hint lines also were an inconsistent action: each card put the hint in a different place, with different words. This change removes them where a button does the same thing (part of F1 to F16).

### After the change (0 faults, 1 accepted)

| Object | View | Main action | Other actions | Next page | Help |
| --- | --- | --- | --- | --- | --- |
| Capy card | `?capy` | 🎁 Give a gift (form) | 🎲 Play, ✨ Wish, 🏛️ Museum | n/a | `?help` |
| Beg post | posted | 🎁 Give a gift | n/a | n/a | `?help` |
| Museum card | `?museum` | 🎁 Give a gift | n/a | n/a | `?help` |
| Portfolio card | `?portfolio` | 📈 Buy (form) | 📉 Sell, 🩳 Short, 🧯 Cover, 🎰 Bets | ◀ ▶ | `?help` |
| Market card | `?market` | 📈 Buy | 📉 Sell, 💼 Portfolio, 💰 Forbes | n/a | `?help` |
| Forbes card | `?forbes` | n/a | n/a | ◀ ▶, 100 friends | `?help` |
| IPO post | posted | 🔔 Bid (form) | n/a | n/a | `?help` |
| Kalshi list | `?kalshi` | pick a market → bet form | n/a | ◀ ▶ | `?help` |
| Bets card | `?bets` | n/a | 🔮 Markets, 💼 Portfolio | ◀ ▶ | `?help` |
| Server markets card | `?markets` | pick a market → trade form | 🔮 Propose (form) | ◀ ▶ | `?help` |
| Market case post | posted | 🧾 Evidence (form) | n/a | n/a | `?help` |
| Court card | `?court` | 🛡️ Defend (form) | n/a | n/a | `?help` |
| Sue hint post | posted | ⚖️ Sue (form) | n/a | n/a | `?help` |
| Profile card | `?profile` | ⚔️ Duel | ⚖️ Sue, 💼 Portfolio | ◀ ▶ for awards | `?help` |
| Help card | `?help` | jump to topic (menu) | n/a | ◀ ▶ through topics | n/a |
| Error card | after a bad command | ❔ Help for that command | n/a | n/a | n/a |

Accepted fault: `?aura`, `?award` and `?duel` from a board have no button, because they need a friend and the text.
The profile card gives Duel and Sue for that friend. A user-select menu for aura and award is possible later.
Reason to accept: no real run showed a need, and it adds a control to each board.

## Phase 3: Checks

Discord draws the cards, so Discord owns the layout, the press feedback and the motion.
The checks below are for what the bot controls.

| Check | Result | Evidence |
| --- | --- | --- |
| 1. Posture and chrome budget | Pass | Transient. A card has no more than 3 control rows (topic or pick menu, page and action buttons). `test_the_fullest_card_stays_inside_the_discord_limits` |
| 2. Content layer and floating control layer | Skipped | Discord owns the message layout. The controls are in the container below the text, as Discord requires. |
| 3. One z-position for each object | Skipped | Discord has no z-layers in a message. |
| 4. Direct manipulation | Pass, with a note | Each action is a button on its object, and the result shows at once as a reply to the card. No action uses a confirm dialog. Undo is not in scope: trades and gifts are game rules, and this change does not change game rules. Discord draws the press feedback. |
| 5. A visible signifier for each action | Pass | Each non-empty cell of the matrix is a labelled button, a labelled menu or a form with a placeholder. No action is a gesture or a hover. |
| 6. Fluid motion | Pass | Emil frequency rule: the paging, buttons and forms do not animate. The capy gift spin, the market chart and the duel keep their frames. Friends do them some times a day, not many times a day. |
| 7. Mobile first | Skipped (px checks) | Discord draws the app. The bot part of the check: forms and pick menus replace typed tickers, ids and mentions, which are hard to type on a phone. |
| 8. Type and colour restraint | Pass | Hierarchy uses `##`, `**bold**` and `-#` subtext, not size. Each card has 1 accent colour. Content text uses Discord's 2 text colours. |
| 9. Worst-case content | Pass | `test_pages_hold_ten_items_for_zero_one_and_many` renders 0, 1 and 23 items. `test_the_fullest_card_stays_inside_the_discord_limits` uses 30 items of 400 characters and 30 long tickers. Pages replace the old cut at 2000 characters. |

This change skips the `references/design-audit.md` web audit, because the target is not a web page.
This change has no screenshots at 375 px and 1280 px. Discord draws the pages, and the bot does not run in this task.

### Emil design review

| Before | After | Why |
| --- | --- | --- |
| Plain text messages, each with its own layout | One card with a topic accent colour | Cohesion: one look for the whole bot |
| "Use `?buy <emoji> <count>`" at the end of each board | 📈 Buy button with a form | Good defaults: the main action is on the object and needs no syntax |
| Lists cut at 2000 characters | ◀ ▶ pages | Handle edge cases invisibly: the friend sees each item |
| Dead buttons after a wait | Controls removed after 5 minutes | Unseen details: no "interaction failed" on an old card |
| Close time as a full date | `<t:unix:R>` relative time | The friend sees "in 3 hours" in their own time zone |
| Many grey choices | One blurple main action on each card | The eye goes to the action that friends do most |
