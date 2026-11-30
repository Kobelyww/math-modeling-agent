---
name: competition-paper
description: Produce an evidence-grounded mathematical modeling competition paper from arbitrary problem statements and verified current-run artifacts.
license: Proprietary
compatibility: agent-app native competition paper runtime
metadata:
  trust: project
  version: "1.0"
---

# Competition Paper

Use this skill for mathematical modeling competition work. It defines quality invariants,
not a fixed tool sequence and not a branch for any particular problem letter or year.

## Problem Structure

- Reconstruct tables, figures, units, constraints, and definitions before reasoning from
  them.
- Detect the actual number and dependency structure of subproblems from the current
  statement. Never assume a fixed number of questions.
- Write the problem background, precise restatement, general assumptions, and data audit
  before the subproblem solution sections.

## Modeling And Solving

- Give each subproblem an explicit objective, inputs, outputs, assumptions, variables,
  equations or algorithm, and acceptance checks.
- Derive the model rather than naming an algorithm. Explain why each equation, objective,
  constraint, parameter, and approximation is needed.
- Execute real code or a verifiable analytical solution. A plan, pseudocode, empty table,
  invented number, or placeholder file is not a solved subproblem.
- Preserve failed approaches and limitations when they affect method selection or the
  conclusion boundary.
- Validate results with the minimum meaningful combination of baselines, diagnostics,
  robustness checks, sensitivity checks, or uncertainty analysis.

## Evidence And Claims

- Numeric claims must trace to current-run code and result artifacts at stable locators.
- External literature can justify a method or contextual statement, but cannot substitute
  for current-run numerical evidence.
- For every experiment, state whether its result supports, limits, falsifies, or fails to
  support a named paper conclusion. State what the evidence cannot prove.
- Never reuse historical paper values, conclusions, or problem-specific wording as if
  they were produced by the current run.

## Section-Level Writing

- Write each subproblem section from a bounded evidence packet containing only the
  relevant contracts, derivation, code, results, figures, and claim locators.
- Build the symbol table after the subproblem derivations so every used symbol is included
  and every listed symbol is used.
- Expand result interpretation beyond restating a table: explain mechanism, magnitude,
  comparison, uncertainty, practical meaning, and conclusion boundary.
- Write the abstract after all results and conclusions are stable.
- Finish with a consistency pass across notation, units, cross-references, citations,
  figures, tables, and claims.

## Completion Standard

Do not claim completion while any required subproblem lacks a verified solution, any
paper claim lacks evidence, any table or figure is missing its source artifact, any
blocking review remains unresolved, or the submission package is stale.
