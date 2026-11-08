# Capyslop UI model

The code, bot text and this model use the same names.
A friend opens a card, reads it, then goes back to chat.
Controls use no more than three rows.

## Things and actions

| Object | State | Actions | Result |
| --- | --- | --- | --- |
| Capy | HP, level, XP, mood, wish, sleep | give, play, wish, museum | Gifts and games change HP. Gifts also give XP. |
| Gift | text, giver, HP change, score, time | give | The judge scores the gift. The museum keeps the funniest. |
| Game | kind, answer, tries | play, answer | A win gives HP. |
| Museum | ten top gifts | view, give | Each row shows rank, gift, giver, score and day. |
| Case | accuser, defendant, claim, defence, verdict | sue, defend | The judge gives a make-believe verdict and sentence. No money is used. |
| Aura | score, title | measure | Every score gives a title. The board keeps the five newest. |
| Award | name, sender, day | award, unaward | The award is shown on the friend's profile. |
| Profile | verdicts, make-believe death marks, capy kills, awards | view, sue | Another friend's profile offers a court claim. |
| Help | topics, command text | view, choose topic | Each topic shows the full command help. |
| Card | pages, current page, actions, timeout | turn page, press action | A control runs its command as the friend who pressed it. |

The bot no longer offers duels, wallets, trades or bets.
Their commands, help topics, buttons and profile sections are gone.
So are their listeners and timed posts.
Old diary/news text and Discord posts stay as history. They are not live controls.
Court cases have no fees, fines, refunds, seizures or market evidence.
The bot no longer asks friends to sue a gift giver.
Hunger stops at its floor and cannot cause a faint.
Only rare harmful gifts can cause a faint. New grudges and wake-blame posts are off.

## Views and actions

| Object | View | Main action | Other actions | Pages |
| --- | --- | --- | --- | --- |
| Capy | `?capy` | Give a gift (form) | Play, Wish, Museum | none |
| Beg post | scheduled | Give a gift | none | none |
| Museum | `?museum` | Give a gift | none | when needed |
| Court | `?court` | Defend (form) | none | none |
| Profile | `?profile` | Sue (form) for another non-bot friend | none | awards |
| Help | `?help` | Choose topic | next or previous page | topics |
| Error | command failure | Help for that command | none | none |

A gift changes HP/XP and adds a museum and diary event.
A court verdict adds to the profile verdict count and diary.
Buttons and forms run commands as the friend who pressed them, not the card opener.
Page and topic controls change only the shared view. Any friend in the channel may use them.

## Card rules

Each text post is one Components V2 card (`discord.ui.LayoutView`).
Each `?ask` answer and reply in its chain gets a separate native Discord voice post.
That post has a play button, waveform and clip length.
Discord bans text in that post. The unchanged text card shows the words that were said.
Other events stay text-only.
Speech notices are Capy cards. They never replace the answer.
`friendbot/ui.py` owns the card. `friendbot/menus.py` owns its actions.

- One container per card.
  Topic colors are Capy brown, Court gold, Friends red and Other blurple.
- Object and list cards use `## emoji Name`.
  Short results have no title.
- Labels use `**Label:**`. Lists use `-` or numbers. Extra notes use `-#` subtext.
- Times use `<t:unix:R>`.
  Mentions use `<@id>`, with allowed mentions off.
- Actions sit below the text. There is at most one primary button.
- Lists page after ten items or 3,800 characters.
  Previous is off on the first page. Next is off on the last page.
  Lists are not cut short without a notice.
- Forms use placeholder text to explain the input.
  Typed syntax stays in help. Cards do not repeat a button with a "Use this command" hint.
- Controls expire after five minutes.
  The bot removes them and keeps the text.
  Restart stops listeners on old cards. Old controls can then fail until timeout.
- Each callback, form and timeout edit checks the channel limits before it posts.
  In TeXackers, the bot permits only capyslop-only and all-bots.

## What the checks prove

Discord handles native layout, press feedback and how cards look.
Local checks read real Components V2 payloads. They test command dispatch, pages, forms and channel limits.
These checks do not connect to Discord.
Offline screenshots show the text the bot makes. They do not show native Discord rendering.
Live posts need their own consent.

`test_ui.py` checks page and text limits, control dispatch, form args, silence in blocked channels and fixed-text lint.
`test_help.py` checks full help and topic pages.
`test_retirement.py` checks the kept commands and cogs, free court and the data cutover.
The changes add no new motion to controls.
Gift, dream and aura frames keep their shared playback helper in `friendbot/frames.py`.
