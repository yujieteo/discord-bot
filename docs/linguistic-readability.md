# Capyslop Textual Interface Readability & Linguistic Invariants

This document records the computational-linguistics audit, register design, before/after quantitative benchmarks, and CI enforcement gate for every textual surface in Capyslop.

## Sociolinguistic Register Architecture

Capyslop deliberately maintains two separate registers so readability improvements never flatten the bot's voice:

1. **Instrumental / System Register** (`?help`, `/slash` descriptions, `hub.menu_card()`, modals, buttons, select menus, usage hints, errors, turn prompts, and game rules):
   - Canonical **British English** (`colour`, `centre`, `defence`, `favourite`, `flavour`, `honour`, `humour`, `neighbour`, `anaesthesia`, `cancelled`, `grey`).
   - Exact **inflectional morphology** (`friendbot.message_text.plural`) across all count templates (`0`, `1`, `2`, `N`), including consonant+`y` (`try -> tries`), sibilants (`match -> matches`, `guess -> guesses`), irregulars (`goose -> geese`), and domain plurals (`capy -> capys`).
   - **Discord typography hygiene**: every `?command` and `/command` reference wrapped in backticks, Unicode ellipses (`…`), balanced markdown spans, consistent `-` list bullets, and terminal punctuation on all `/slash` descriptions.
   - **Pragmatic & cognitive clarity**: imperative verb-first help summaries (`<= 95` chars), two-tier mobile-scannable help details (summary line + syntax line), human-readable `usage=` signatures (zero leaked Python parameter names like `<spec>`, `[extra]`, `[rest]`, `<identifier>`), concrete error recovery hints, and controlled terminology (`Servers`, `Command Centre`, `Four in a Row`, `Would You Rather`, `Capyslop`).
   - **Discord API hard-limit safety**: strict automated verification against modal/label (`<= 45`), button (`<= 80`), select option/slash description (`<= 100`), and Component V2 page (`<= 3500`) caps.
2. **In-Character Capybara Persona Register** (`*_LINES`, `DREAM_LINES`, `ORACLE`, `ADVICE`, `LAST_WORDS`, `DRAW_BLOCKED`, `EXECUTIONS`):
   - Protected by automated **Persona Register Preservation Guards** verifying `>= 95%` lowercase deadpan cadence, `>= 80%` signature capybara lexicon density (`hot spring`, `orange`, `duck`, `goose`, `melon`, `nap`, `soup`, `pond`, `capy`), and short paratactic rhythm (`<= 7.5` words/sentence).

## Before / After Quantitative Benchmarks

Measured directly by booting the live bot (`build_bot()` + `setup_hook()`) via `scripts/bench_linguistics.py`:

| Metric | Pass 0 (Baseline) | Pass 5 (Converged) | Delta |
|---|---:|---:|---:|
| **Total objective linguistic defects** | **234** | **0** | **-100%** |
| Unbackticked `?command` tokens in help/UI | 137 | 0 | -137 |
| Morphological / singular-plural errors | 23 | 0 | -23 |
| Stiff / calque system phrasings | 20 | 0 | -20 |
| Controlled-terminology drift (`Guilds`, casing) | 17 | 0 | -17 |
| Opaque Python parameter signatures (`<spec>`, `[extra]`, …) | 12 | 0 | -12 |
| Dialect mismatches (US vs canonical UK) | 8 | 0 | -8 |
| ASCII `...` ellipses in prose/placeholders | 7 | 0 | -7 |
| Oversized help overview summaries (`> 100` chars) | 4 | 0 | -4 |
| Slash descriptions missing terminal punctuation | 3 | 0 | -3 |
| Discord API cap overflow (`SaveClipModal` 52 > 45 chars!) | 1 | 0 | -1 (live 400 crash fixed) |
| Dead-end system errors lacking recovery hint | 1 | 0 | -1 |
| Double punctuation artifacts | 1 | 0 | -1 |
| Help overview summary mean / p95 / max chars | 51.4 / 94 / 184 | 45.8 / 68 / 87 | -11% / -28% / -53% |
| Imperative-verb-first help summaries | 85.7% | 100.0% | +14.3 pp |
| Imperative-verb-first `/slash` descriptions | 88.9% | 100.0% | +11.1 pp |
| Help detail max single-line chars (mobile wrap) | 316 | 176 | -44.3% |
| Help detail mean words / sentence | 9.79 | 8.19 | -16.3% |
| Help detail passive constructions | 1 | 0 | -100% |
| Help detail Flesch Reading Ease | — | 83.38 | Plain conversational |
| Help peak page fill (`PAGE_LIMIT = 3500`) | 3497 (99.9%) | 3321 (94.9%) | +176 chars headroom, 0 orphans |
| Persona lowercase cadence (123 lines) | 100.0% | 100.0% | Preserved |
| Persona signature lexicon density | 84.55% | 84.55% | Preserved |
| Persona mean words / sentence | 5.48 | 5.48 | Preserved |

## Running & CI Enforcement

```sh
nix develop --command python scripts/bench_linguistics.py --verbose --check
nix develop --command python -m unittest tests.test_linguistics -v
```

Both `scripts/bench_linguistics.py --check` (running in parallel alongside `ruff` and `basedpyright`) and `tests/test_linguistics.py` are enforced in `.github/workflows/checks.yml`.
