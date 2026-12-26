---
status: proposed
date: 2026-12-20
decision-makers: Anna Tomashuk
consulted: supervisor
---
# Evaluate repaired applications through WebGen UI scenarios

## Context and problem statement

The selector and the requirement-based judge can report `FAIL` and trigger a
repair, but this does not by itself show whether the repaired application is
better for a user. Using the same judge as the outcome metric would make the
comparison circular. The WebGen-Bench test set includes UI scenarios
(`ui_instruct`) that were not supplied to the selector, judge or repair coder.

## Considered options

1. Compare only the number of `FAIL` verdicts returned by the judge.
2. Use the generic critic as the outcome evaluator.
3. Run each application through the held-out WebGen UI scenarios in a browser
   agent that cannot read the application source code.

## Decision outcome

Use option 3 as an independent outcome measure. `webgen_ui_eval` starts a
copy of an application, gives a browser agent a screenshot and numbered
interactive elements for one `ui_instruct` case, and records `YES`,
`PARTIAL` or `NO`. The primary per-run score is
`(YES + 0.5 * PARTIAL) / all cases`.

The baseline and repaired variants are evaluated with the same configuration,
seed, task set and scenarios. The scenarios remain outside the input of the
selector, judge and repair coder.

### Consequences

- The evaluator needs Playwright and a local browser runtime.
- The evaluator has its own model cost and stochastic variation, so it is
  reported separately from generation, selection, judging and repair.
- A single UI evaluation is not sufficient for a significance claim; repeated
  runs or an explicit noise measurement are needed before final conclusions.
- The evaluator measures user-visible behaviour only. It does not validate
  all code-level, security or semantic requirements.

## Pros and cons of the options

### Option 1: judge verdict counts

- Good: cheapest and already recorded by the repair pipeline.
- Bad: cannot establish whether fewer `FAIL` values mean a better application.

### Option 2: generic critic as outcome evaluator

- Good: reuses an existing agent implementation.
- Bad: another code-reading LLM judge is not independent and repeats the same
  evaluation bias the study aims to examine.

### Option 3: WebGen UI evaluation

- Good: scenarios are held out from the pipeline and the agent observes only
  the visible application.
- Bad: requires browser tooling, additional model calls and explicit handling
  of evaluator noise.
