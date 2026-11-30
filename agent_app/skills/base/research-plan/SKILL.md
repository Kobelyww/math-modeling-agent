---
name: research-plan
description: Build evidence-led research plans with a unique question, method fit, minimum efficient experiments, and explicit experiment-to-conclusion links.
license: Proprietary
compatibility: agent-app native competition paper runtime
metadata:
  trust: built-in
  version: "1.0"
---

# Research Plan

Use this skill when framing a research question, selecting a method, or designing
experiments. Do not place run-specific facts, numbers, assumptions, or results in this
skill.

## Problem Statement

- State the scientific or modeling question precisely enough to be falsifiable.
- Make the question distinct from a copied benchmark task and from broad goals such as
  "improve performance."
- Identify the insight the work is intended to produce, not merely the artifact it will
  build.

## Motivation And Justification

- Explain why the question matters and why it needs investigation.
- Separate established background from the unresolved issue.
- State how the question differs from nearby work and what decision or understanding
  would change if it were answered.

## Related Work

- Synthesize the most relevant work by method, assumption, evidence, and limitation.
- Use related work to test novelty and method fit, not to assemble a list of citations.
- Record the precise distinction between the proposed work and existing evidence.

## Proposed Method Or Framework

- Choose the smallest method capable of answering the research question.
- Introduce a new model only when the question genuinely requires a model-level
  contribution. New objectives, evaluation methods, or decision frameworks do not
  automatically require a new model.
- State variables, assumptions, mechanisms, expected observables, and failure modes.
- Explain why the method can answer the question before describing implementation
  detail.

## Minimum Efficient Experiment Design

- Design the minimum set of experiments that can discriminate between the important
  claims or candidate explanations.
- Avoid exhaustive combination searches unless the research question requires them.
- For every experiment, state all of the following:
  - the question or claim being tested;
  - the controlled comparison and observable evidence;
  - the paper conclusion the evidence may support, limit, or falsify;
  - the conclusion the experiment cannot establish;
  - the acceptance criterion and failure interpretation.
- Remove experiments that cannot be connected to a paper conclusion, or rewrite the
  research question until the connection is testable.
- If the minimum experiment set is still infeasible, narrow the research question before
  adding shortcuts or placeholders.

## Required Plan Output

Return a structured plan containing the research question, motivation, related-work
distinction, proposed method, assumptions, minimum experiment matrix, evidence
requirements, experiment-to-conclusion map, risks, and scope boundaries.
