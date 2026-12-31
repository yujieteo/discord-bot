# Remove the old money and duel data

> **Historical archive note:** This runbook records the original economy/duel table retirement. The `court`, `profiles`, `awards`, and `aura` commands were subsequently retired from the bot's command surface as well, while their SQLite table schemas remain intact in `friendbot/storage_schema.py` so existing production databases continue to open cleanly without data loss.

This change drops data while the bot is offline. It is not a normal startup step.
The captain must agree to the real desktop table drops. No one may run them there without consent.
A code merge does not grant that consent. Nor does it deploy the change.
Never run a test on the service database.

## What changes

The bot no longer registers duel, market, buy, sell, short, cover, bid, portfolio, forbes, kalshi, bet, bets, markets, trade, propose or evidence.
It removes their listeners and loops. Their external requests, data writes and UI actions are gone too.
Court and defend stay as free comedy. They keep verdict history, make-believe sentences and diary events.
The bot needs no wallet and creates none.

The change drops the live tables below. There is no payout, settlement or refund. Nothing is converted or paid to make up for the loss:

- wallets
- market_stocks, market_history, market_ticks, market_events
- market_shares, market_buys, market_shorts, market_channels
- ipos, ipo_bids, bets
- predict_markets, predict_positions, predict_evidence
- records, rivalries

All other tables stay. These include the history of pets, gifts, faints and kills.
They also include awards, aura titles, verdicts and old diary/news.
No Discord posts are deleted.
The bot stops asking friends to sue a gift giver.
The bot no longer posts messages that blame friends when capy wakes.
Commit 71a894a removed the grudge table and the code that used it.
The bot no longer creates that table. An old live database may still have a `capy_grudge` table.
The bot does not read or write it.

## Steps after approval

Run commands as the service account. Its Python packages must be ready.
Use `nix develop -c` in a checkout for this.
Use the real database path in place of `$DB`.
The command fails if that database does not exist. It does not make one.

1. Get the captain's clear consent to delete the real old tables.
   Stop the bot service and all other database writers.
   Keep it stopped until the new code is in place.
   Make sure an old auto-restart cannot bring back the old writers.
   Save the old service and code settings for rollback.
2. Check current holdings and balances in private: `python -m friendbot.retirement inspect --db "$DB"`.
   This shows table counts and total wallet cash, not names or IDs.
   Keep this check and the backup private. Do not post them to Discord.
3. Run `python -m friendbot.retirement migrate --db "$DB"`.
   It reserves SQLite write access and reads the totals again.
   It blocks other writes while it backs up and deletes data.
   You must still stop the service. A lock cannot stop the old bot from writing after this change.
4. Install and start the new bot.
   Check that the service works. Check that commands load and the old commands are gone.
   Check that pet, profile and court data can still be read.
   Get the needed consent before any live Discord test post.
   Startup fails if the database still has old tables.
5. Only after a sound deploy, run `python -m friendbot.retirement deployed --db "$DB"`.
   This saves the deploy time once. A repeat run cannot extend the backup's life.
   Do not run this step if the deploy failed.
   The deploy owner must run it as part of the deploy. Do not leave it for the captain to ask later.

## Backup and restore proof

The only backup made is `.<database filename>-economy-retirement/verified.sqlite3`. It is next to the live database.
The folder has mode 0700. The file has mode 0600.
The service account that runs the command owns both.
The command never reuses a backup folder that exists.
The full backup stays apart from the live database.

SQLite's backup API makes a full, consistent copy.
The command restores it to a scratch database in the private folder.
It checks integrity. It checks the full logical dump against the locked source.
It checks the scratch restore and then removes it.
Then it drops the old tables and saves a record of the change. Both commit in one transaction.
It turns on secure delete for the table drops.
The private full backup holds both kept and dropped records. Do not publish it.

If backup or restore fails, the live tables are not changed.
A crash before commit can leave the private backup folder behind.
A retry will not overwrite it. Keep the service stopped.
Check the live schema and backup integrity.
Move the failed run's folder aside in private. Get consent before a retry.
Do not delete a backup just to let a retry run when its state is unclear.
The expiry rule does not cover backups moved aside.
Check those copies during recovery, before the deploy ends.

To roll back before expiry, first stop the bot.
Use SQLite's backup API to restore the checked backup to a separate file.
Check that file's integrity.
Get the right consent to restore data. Then replace the live database.
Restore the old code too, before restart.
The backup lacks any kept data that changed since the cutover.
Do not overwrite those changes without telling the owner.

## Seven-day expiry

Only the new, checked backup expires. It expires seven days after the successful deploy time.
It cannot expire before that time is set. This holds even if the data change was much earlier.
Cleanup runs on startup and in a loop that runs every five minutes. That loop does only this cleanup.
If the bot is offline at expiry, cleanup runs at the next startup.
It makes no new Discord posts. It makes no network requests or model calls.

Cleanup checks the saved digest. It rejects symbolic links and changed files.
It then unlinks only `verified.sqlite3`.
It leaves older backups, other files in that folder and other backup systems alone.
After a crash, cleanup can mark a missing target as expired.
If a backup has changed, the operator must check the error.
It does not grant consent to delete an unknown file.
Manual cleanup uses `python -m friendbot.retirement cleanup --db "$DB"` with the same checks.
The saved record stays. It prevents a repeat cutover or a new deploy time.
