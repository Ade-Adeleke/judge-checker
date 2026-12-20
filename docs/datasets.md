# Datasets

No datasets are committed to this repository. Any dataset used in tests, docs or examples is
downloaded by a script, and its licence is recorded here first.

| Dataset | Licence | Used in | Download script |
|---|---|---|---|
| Synthetic example (binary, ordinal, pairwise, three-annotator and corrected pass rate) | Generated, no external data (Apache-2.0 with this repo) | `examples/`, tests | `examples/make_example.py` (`--kind binary\|ordinal\|multi\|pairwise\|corrected`) |
| Length probe filler sentences (`FILLER`): neutral sentences that only continue the text, with no claim about correctness, quality or any topic | Written for this project (Apache-2.0 with this repo) | the length probe, shipped in the package | None: the list is in `src/judge_checker/probes/filler.py` |
