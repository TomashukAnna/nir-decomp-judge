---
status: proposed
date: 2026-12-16
decision-makers: Anna Tomashuk
consulted: research supervisor
---
# Select requirement-bank cards before the repair loop

## Context and problem statement

The repair loop accepts a specification, a requirement JSON file and an
application. In the intended experiment, a new WebGen-Bench specification has
no hand-written requirement file. The loop must therefore receive selected bank
cards without using the held-out WebGen test requirements as a source.

## Considered options

1. Prepare a requirement JSON file by hand for every generated application.
2. Let the repair loop select bank cards from the specification before its first
   judgment.
3. Ask Qwen to generate a new list of requirements for every application.

## Decision outcome

Choose option 2. The top-level run uses the already evaluated
Qwen + facet + E5 selector. It receives only the English specification and the
train-derived requirement bank, writes the selected cards with routing evidence
to the run output, and converts their reusable criteria into the judge input.
The repair loop then treats that generated JSON as its fixed checklist for all
iterations of the same application.

### Consequences

- Selection and judging are traceable separately, while one parent MLflow run
  records the combined application-level experiment.
- The selected checklist is fixed before the first judgment; later repair
  iterations cannot change the evaluation target.
- The selector can be evaluated and replaced independently of the repair loop.
- Some generic bank criteria may need future parameter extraction before they
  can represent values explicitly stated in a specification, such as a color.

## Pros and cons of the options

### 1. Hand-written requirement JSON

- Good: easy to inspect for one smoke run.
- Bad: does not scale to 101 applications and leaks human effort into the
  evaluated pipeline.

### 2. Select from the bank before repair

- Good: makes the bank an explicit, reusable part of the pipeline and preserves
  the held-out test policy.
- Bad: incorrect selection can omit a useful requirement or add an irrelevant
  one; this is measured separately in the selector study.

### 3. Generate new requirements for every application

- Good: can express highly specific details from a specification.
- Bad: adds an LLM call and makes the checklist less reusable and less
  comparable across applications.
