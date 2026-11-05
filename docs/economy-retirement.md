# Economy and duel cutover

This is an offline, destructive migration, not a normal startup migration.
The captain must approve deletion of the real desktop database tables before
any operator runs it there. Merging this code is not that approval and does not
deploy it. Never point a test at the service database.

## What changes

The bot no longer registers duel, market, buy, sell, short, cover, bid,
portfolio, forbes, kalshi, bet, bets, markets, trade, propose or evidence.
Their listeners, loops, external requests, storage writers and UI actions are
removed. Court and defend remain free comedy with verdict history, fictional
sentences and diary events. No wallet is needed or created.

The migration deletes these active tables, without payout, settlement, refund,
conversion or compensation:

- wallets
- market_stocks, market_history, market_ticks, market_events
- market_shares, market_buys, market_shorts, market_channels
- ipos, ipo_bids, bets
- predict_markets, predict_positions, predict_evidence
- records, rivalries

It retains all other tables, including pet/gift/faint/kill/grudge history,
awards, aura titles, verdicts and historical diary/news. It does not delete
Discord messages. Automatic sue-the-giver suggestions stop. The resilient-pet
rules stop new grudges and wake-blame messages; old grudge rows stay unused.

## Approved deployment procedure

Run commands as the service account, with its Python dependencies available
(`nix develop -c` in a checkout). Substitute the actual database path for
`$DB`. The command refuses a nonexistent database rather than creating one.

1. Obtain the captain's explicit approval to delete the real retired tables.
   Stop the bot service and all other database writers. Keep it stopped until
   the new code is installed. Prevent an old automatic restart from bringing
   the retired writers back. Record the old service/code configuration for
   rollback.
2. Recheck current holdings and balances privately:
   `python -m friendbot.retirement inspect --db "$DB"`.
   This prints table counts and total wallet cash, not identities. Keep this
   inspection and the backup private; do not post them to Discord.
3. Run `python -m friendbot.retirement migrate --db "$DB"`.
   It acquires a SQLite write reservation, rereads the aggregates, and keeps
   other writers blocked while backing up and deleting. Stopping the service
   is still necessary: a database lock alone cannot prevent an old bot from
   writing again after migration.
4. Install/start the new bot. Check the service is healthy, commands registered,
   retired commands absent, and retained pet/profile/court data readable.
   Do not send live Discord test posts without their applicable approval.
   Startup refuses databases that still contain retired tables.
5. Only after successful deployment, run
   `python -m friendbot.retirement deployed --db "$DB"`.
   This records the deployment time once. Repeating it cannot extend retention.
   Failed deployment must not run this step. The deployment owner runs it as
   part of completing deployment, not as a later captain reminder.

## Backup and restoration proof

The migration creates only
`.<database filename>-economy-retirement/verified.sqlite3` beside the active
database. Its directory has mode 0700 and its file mode 0600, owned by the
service account running the command. No existing backup directory is reused.
The complete backup stays separate from the active database.

SQLite's backup API makes a consistent full copy. The migration restores it
into a disposable database inside the private directory, checks integrity and
compares the full logical dump against the locked source. It removes the
scratch restoration after checking it. Only then does it drop retired tables
and commit migration metadata together in one transaction. Secure deletion
is enabled for the table drops. The private full backup includes retained
records as well as retired ones; it must not be published.

If backup or restoration fails, active tables remain intact. A crash before
the transaction commits can leave the private backup directory behind. A retry
refuses to overwrite it. Keep the service stopped, inspect active schema and
backup integrity, then move the failed attempt's directory aside privately
before an approved retry. Never delete an uncertain backup to make a retry
work. Backups moved aside are not automatically covered by this migration's
expiry policy; review them during recovery before completing deployment.

Before expiry, rollback requires stopping the bot, restoring the verified
backup through SQLite's backup API to a separate file, checking integrity,
and replacing the active database only with the appropriate data-restoration
approval. Also restore the previous code before restarting. Retained changes
made after cutover are not in that backup; do not silently overwrite them.

## Seven-day expiry

Only the new verified migration backup expires, exactly seven days after the
successful-deployment anchor. Before that anchor it does not expire, even if
migration happened much earlier. Cleanup runs on startup and in the existing
five-minute pet loop. Offline expiry catches up at the next startup. No new
Discord posts, network requests or model calls are involved.

Cleanup checks the recorded digest and refuses symbolic links or changed
files, then unlinks only `verified.sqlite3`. Older backups, other files in the
directory, and unrelated backup systems are untouched. Missing targets after
a crash are safe to finish marking expired. A changed backup is an operator
error to investigate, not permission to delete an unknown file. Manual cleanup
uses `python -m friendbot.retirement cleanup --db "$DB"` and follows the same
checks. The metadata remains to prevent repeat migration or a renewed anchor.

## Local validation

`tests/fixtures/pre_retirement.sql` preserves the old schema and realistic
holdings/court/pet examples from the former tests and message samples. It is
not a copy of the captain's live database. Tests prove restore-before-delete,
failure rollback, retention boundaries, restart/offline cleanup, permissions,
retained history and free court. Run `nix develop -c ./scripts/check.sh`.
