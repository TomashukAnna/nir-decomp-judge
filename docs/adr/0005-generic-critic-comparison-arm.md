---
status: proposed
date: 2026-12-16
decision-makers: Anna Tomashuk
consulted: research supervisor
---
# Use a generic critic as the no-bank comparison arm

## Context and problem statement

The experiment compares application generation with and without a prepared
requirement bank. A fair no-bank arm must let a judge inspect the same
specification and application, but it must not receive selected bank cards,
manual requirements or held-out WebGen acceptance cases.

## Considered options

1. Do not add a judge: compare the bank pipeline only with one-shot generation.
2. Add a generic judge that only reports an assessment and does not trigger
   repairs.
3. Add a generic critic that derives bounded repair issues from the
   specification, then sends them to the same repair coder as the bank arm.

## Decision outcome

Choose option 3. The generic critic sees only the specification and application
directory, identifies at most eight evidence-backed failures and produces a
strict JSON repair request. It may return no issues. The existing isolated Qwen
repair coder receives its issues, and the critic rechecks the copied application
for at most two repair iterations.

### Consequences

- The no-bank and bank arms share the same repair model, permissions and repair
  limit; their source of critique is the primary difference.
- The generic critic has no predefined checklist and may overlook requirements
  that a bank card would make salient.
- A judge that only reports an assessment would leave the final application
  identical to one-shot generation and could not test quality improvement.

## Pros and cons of the options

### 1. One-shot generation only

- Good: cheapest baseline.
- Bad: cannot distinguish the value of a generic judge from the value of the
  requirement bank.

### 2. Generic assessment without repair

- Good: measures whether the model can notice problems without a bank.
- Bad: cannot improve the application and therefore is not comparable on final
  quality with the repair pipelines.

### 3. Generic critic with repair

- Good: isolates the effect of prepared requirements while retaining the same
  code-repair mechanism as the bank arm.
- Bad: costs extra tokens and relies on the critic's own unstructured choice of
  what to inspect.
