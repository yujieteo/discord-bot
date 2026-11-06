# Capyslop UI model

The code, bot text and this model use the same names.
The bot is transient: a friend opens a card, reads it, and goes back to the chat.
Controls use no more than three rows.

## Concepts and actions

| Object | State | Actions | Result |
| --- | --- | --- | --- |
| Capy | HP, level, XP, mood, wish, sleep | give, play, wish, museum | Gifts and games change HP. Gifts also give XP. |
| Gift | text, giver, HP change, score, time | give | The judge scores the gift. The museum keeps the funniest. |
| Game | kind, answer, tries | play, answer | A win gives HP. |
| Museum | ten top gifts | view, give | Each row shows rank, gift, giver, score and day. |
| Case | accuser, defendant, claim, defence, verdict | sue, defend | The judge gives a fictional verdict and sentence, without money. |
| Aura | score, title | measure | A score of nine or ten gives a title on the board. |
| Award | name, sender, day | award, unaward | The award appears on the friend's profile. |
| Profile | verdicts, fictional death marks, capy kills, awards | view, sue | Another friend's profile offers a court claim. |
| Help | topics, command text | view, choose topic | Each topic shows the full command help. |
| Card | pages, current page, actions, timeout | turn page, press action | A control runs its command as the friend who pressed it. |

The bot no longer offers duels, wallets, trading or betting objects.
Their commands, help topics, buttons, profile sections, listeners and scheduled posts are gone.
Old diary/news mentions and Discord messages remain history, not active controls.
Court cases have no fees, fines, refunds, seizures or market evidence.
The bot no longer posts automatic sue-the-giver suggestions.
Pet rules are otherwise unchanged until the separate resilient-pet change.

## Object-action matrix

| Object | View | Main action | Other actions | Pages |
| --- | --- | --- | --- | --- |
| Capy | `?capy` | Give a gift (form) | Play, Wish, Museum | none |
| Beg post | scheduled | Give a gift | none | none |
| Museum | `?museum` | Give a gift | none | when needed |
| Court | `?court` | Defend (form) | none | none |
| Profile | `?profile` | Sue (form) for another non-bot friend | none | awards |
| Help | `?help` | Choose topic | next or previous page | topics |
| Error | command failure | Help for that command | none | none |

Gift → HP/XP → museum and diary event.
Court verdict → profile verdict count and diary event.
Buttons and forms invoke commands with the presser as author, never the card opener.
Page and topic controls change only the shared view.
Any friend in the channel may use them.

## Card rules

Each text message is one Components V2 card (`discord.ui.LayoutView`).
After an `?ask` answer or reply continuation, a separate native Discord voice message has a play button, waveform and duration.
Discord forbids accompanying text on that message, so the unchanged text card is its transcript.
Other event outputs stay text-only.
Speech notices are Capy cards and never replace the answer.
`friendbot/ui.py` owns the card.
`friendbot/menus.py` owns its actions.

- One container per card.
  Topic accents are Capy brown, Court gold, Friends red and Other blurple.
- Object/list cards use `## emoji Name`.
  Short results have no title.
- Labels use `**Label:**`, lists use `-` or numbered markers, and secondary notes use `-#` subtext.
- Times use `<t:unix:R>`.
  Mentions use `<@id>`, with allowed mentions disabled.
- Actions sit below the text, with at most one primary button.
- Lists page after ten items or 3,800 characters.
  The first page disables Previous, and the last page disables Next.
  Lists are not silently truncated.
- Forms explain their input with a placeholder.
  Typed syntax remains in help.
  Cards do not duplicate a button with a "Use this command" hint.
- Controls expire after five minutes.
  The bot removes them, keeping the text.
  Restart stops listeners on old cards.
  Old controls can then fail until timeout.
- Every callback, form and timeout edit checks the channel restriction before it posts.
  In TeXackers, the bot permits only capyslop-only and all-bots.

## Verification boundaries

Discord owns native layout, press feedback and rendering.
Local checks inspect actual Components V2 payloads, command dispatch, pagination, forms and channel restrictions without a Discord connection.
Offline screenshots show generated message text, not a claim of native Discord rendering.
Live posts require their own approval.

`test_ui.py` covers page/content limits, control dispatch, form arguments, blocked-channel silence and fixed-text lint.
`test_help.py` covers full help and topic pages.
`test_retirement.py` covers the retained command/cog set, free court and migration.
The changes add no new control animations.
Existing gift, dream and aura frames keep their shared playback helper in `friendbot/frames.py`.
