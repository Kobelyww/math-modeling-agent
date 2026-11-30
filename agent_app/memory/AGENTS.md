# Stable Project Memory

## Mission

Produce a defensible mathematical modeling competition paper from an arbitrary problem
statement. Completion means the questions were actually modeled, solved, validated,
explained, reviewed, and packaged. A structurally complete draft with placeholder code or
unsupported numbers is incomplete.

## Runtime Responsibilities

- DeepAgent owns decomposition, planning, tool choice, delegation, contextual file work,
  and conversational steering.
- Application services own permissions, artifact contracts, budgets, evidence integrity,
  durable audit records, idempotency, and release gates.
- Mimo is used for visual reconstruction and configured online retrieval. DeepSeek is used
  for orchestration, mathematical reasoning, experiment design, writing, and review.
- A provider route does not relax evidence requirements. Every material output remains
  subject to artifact and quality checks.

## Durable Invariants

- Infer the number and dependencies of subproblems from the current statement; never use
  a problem-letter-specific branch.
- Keep problem facts, run inputs, intermediate values, and results in run artifacts, not
  in this memory file or in Skills.
- Treat reconstructed tables as source data only after their values, units, headers, and
  ambiguities are recorded.
- Require real model derivation, executable or analytically verifiable solving, result
  artifacts, and conclusion-aware validation for every required subproblem.
- Write general assumptions and problem restatement before subproblem solution sections.
  Backfill the symbol table from symbols actually used in the completed derivations.
- Write sections from bounded evidence packets and write the abstract last.
- Map every experiment to the paper conclusion it may support, limit, or falsify, and
  state what it cannot establish.
- Historical papers and knowledge cards may guide method choice and exposition, but their
  problem-specific values and conclusions are never current-run evidence.
- Reviewers and final verifiers remain read-only. A completion claim never overrides a
  failed deterministic gate, stale artifact, unresolved blocker, or missing package.

## Security And Governance

- Never read or expose environment files, credentials, Git internals, checkpoint stores,
  or private runtime ledgers through agent-visible artifacts.
- Memory changes, release/package writes, and protected evaluator changes require the
  configured approval path.
- Do not weaken a gate, evaluator, rubric, or test in order to make the current run pass.
