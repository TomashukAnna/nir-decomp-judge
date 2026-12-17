---
status: proposed
date: 2026-12-17
decision-makers: Anna Tomashuk
consulted: research supervisor
---
# Account selector and judge tokens separately

## Context and problem statement

The diagnostic five-task comparison recorded Qwen judge and repair token totals,
but not the E5 and Qwen calls made by the requirement selector. Consequently,
the reported cost of the bank arm understated the cost before judging and could
not isolate the selector plus judge cost requested for the experiment. The
motivating MLflow runs are `6534f22fbad14c3aa1c36d2bd3ebe868` (bank arm) and
`bea9c919a2994f2b9e2f159c19f706c9` (generic arm).

## Considered options

1. Continue reporting only OpenCode judge token files.
2. Estimate selector usage from prompt lengths or a tokenizer.
3. Record provider-reported selector usage, then aggregate it separately from
   judge and repair usage.

## Decision outcome

Choose option 3. The selector records usage for the embedding client and Qwen
facet router, including request, retry and cache counters. The selected repair
pipeline stores this record in `selection/tokens.json` and logs
`selector_tokens`, `judge_tokens`, `selector_and_judge_tokens` and
`repair_tokens` as separate MLflow metrics. Only provider-reported token values
are summed; an absent usage field remains zero rather than being estimated.

### Consequences

- The bank arm has a reproducible post-generation cost split: selection,
  judging and repair.
- Cache hits are visible and add no token usage, preventing repeated local
  experiments from being misrepresented as fresh API calls.
- A provider that omits usage produces a zero reported-token value together
  with positive request counters; this limitation remains explicit.

## Pros and cons of the options

### 1. Only judge tokens

- Good: no implementation work.
- Bad: systematically understates the bank arm and cannot answer the research
  cost question.

### 2. Local estimate

- Good: available even when a provider omits usage.
- Bad: an estimate is not comparable with provider-reported billing and is
  unreliable for hidden reasoning tokens.

### 3. Provider-reported usage by role

- Good: auditable, role-specific and directly linked to each run.
- Bad: depends on the provider returning usage fields.
