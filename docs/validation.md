# Code checks

Run `nix develop -c ./scripts/check.sh`.
The gate runs each step, shows all failed steps, and exits with a nonzero code if any step fails.
A test pass alone is not a full gate pass.

## Blueprint source

The old Power of 10 tool is gone.
These checks use [Blueprint main](https://github.com/yujieteo/blueprint/tree/6f7e29da98ad3f98812b56f922886a60364d27e3).
Its source commit is `6f7e29da98ad3f98812b56f922886a60364d27e3`.
PR 1 was merged into main at this source.
No draft branch is used.

`bin/rules`, `bin/mdgrade`, their AWK files and their rule list are exact source copies.
`blueprint.lock` pins each source hash.
`scripts/blueprint_source.py` checks the full file set and hashes before use.
Missing, changed or linked source files fail.
The MIT notice is in `bin/BLUEPRINT-LICENSE`.
No fetch, token or model call is needed to run them.

## Strict limits

`rules.conf` uses the source's supported rule list.
Files must have at most 350 lines.
Each function must have at most 35 lines.
Docs must score below grade 4.0.
There are no old-code caps, debt lists or grace paths.
Old code and new code use the same limits.
Long files, long functions and hard-to-read docs still fail.
Do not raise a limit to get a green result.

The gate also checks for loops with no bound, self calls, dropped errors, run-time code, global writes and check-off lines.
The source's hot-code and language-name rules stay on.
The source tools do not scan their own copied code.
The hash check guards those files, and ShellCheck checks their shell code.

## Checks that fit this bot

- Ruff keeps all the project's strict rules and its format check.
- Strict Pyright reads every Python file in the Git file list, plus new files not yet staged.
  It does not use Blueprint's text check, which only reads basedpyright's config.
- The Python token check bans comments while keeping SQL strings as code data.
  Blueprint's text scan marks many such strings as comments.
  A shebang and a `# https://` source credit remain valid.
  Check-off comments are no longer allowed.
  Shell and AWK files still use the source's comment rule.
- Pytest stays. Its tests prove bot state and Discord flows.
  Deleting tests to meet the source's native-test ban would lose checks.
- The bot needs Discord callbacks. The source's Python function-value scan also flags plain class methods as nested functions.
  Run `scripts/blueprint-check --function-values` to see that full scan.
  It returns nonzero on findings, but is not part of the required gate.
  This is an explicit gap, not a claim that all function-value rules pass.

The two source shell scripts use the same ShellCheck source-path flags as Blueprint.
The bot's own shell scripts keep all ShellCheck rules on.
The Git version test and full pytest run still run if the Blueprint stage fails.
Pytest uses the real pinned goosemarklint tool from the Nix shell.
No stub stands in for it.

## Scope and proof

`scripts/blueprint-check` runs the pinned source rules and doc grade.
It returns nonzero on any failure.
The tests use the real source tools on small valid and invalid files.
They check line limits, loops, self calls, check-off lines, new files, missing inputs, source hashes and doc grade.

The source scanner reads text, not a full syntax tree.
A clean scan does not prove the code is safe or correct.
These checks do not run a live model, post to Discord or touch the bot's real data.
There is no GitHub Actions workflow in this repo.
A local result is not a remote CI result.
