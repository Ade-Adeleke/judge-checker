# judge-checker

**Check whether your LLM judge can be trusted, and correct the scores it produces.**

Every eval tool asks an LLM for a score. judge-checker tells you whether to believe it.

> Status: early development. This 0.0.1 release is a placeholder; no functionality yet.

## Planned

- Agreement between your judge and human labels, with chance-corrected statistics
- Bias probes (position, length, self-preference)
- Pass rates corrected for the judge's error rate, with confidence intervals
- Adapters for Inspect, DeepEval, Promptfoo and MLflow

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). A synthetic example dataset lives in `examples/`
(regenerate it with `python examples/make_example.py`).

## Licence

Apache-2.0
