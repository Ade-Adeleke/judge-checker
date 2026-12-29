"""Commands: ``validate``, ``compare``, ``estimate``, ``probe``, ``reliability``, ``report``."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer
from pydantic import ValidationError

from judge_checker._example_data import EXAMPLE_FILES, example_source
from judge_checker._version import __version__
from judge_checker.api import compare_judges, estimate, probe, validate
from judge_checker.card import JudgeCard
from judge_checker.errors import InputError, JudgeError
from judge_checker.io import load_items, load_labels, load_trials
from judge_checker.judges.cache import VerdictCache
from judge_checker.judges.config import load_judge
from judge_checker.judges.llm import _ATTEMPTS, LLMJudge
from judge_checker.judges.runner import plan_calls
from judge_checker.stats.compare import ComparisonCard
from judge_checker.stats.reliability import ReliabilityCard, check_reliability

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Check whether an LLM judge can be trusted.",
)

_FORMATS = {"json": "card.json", "md": "card.md", "badge": "badge.json"}
_RELIABILITY_FORMATS = ("json", "md")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"judge-checker {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Check whether an LLM judge can be trusted."""


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)


def _parse_formats(text: str, allowed: Collection[str] = tuple(_FORMATS)) -> list[str]:
    use = f"use {', '.join(allowed)} or a comma list such as json,md"
    formats: list[str] = []
    for part in text.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in allowed:
            _fail(f"unknown --format {name!r}; {use}")
        if name not in formats:
            formats.append(name)
    if not formats:
        _fail(f"--format is empty; {use}")
    return formats


_SCALES = ("binary", "ordinal", "nominal", "pairwise")
_LEVELS = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")


def _parse_levels(text: str, scale: str) -> tuple[int, int]:
    if scale != "ordinal":
        _fail(f"--levels only applies to --scale ordinal, not {scale}")
    match = _LEVELS.match(text)
    if match is None or int(match[1]) >= int(match[2]):
        _fail(f"--levels {text!r} is not a scale; use MIN-MAX with MIN below MAX, such as 1-5")
    return int(match[1]), int(match[2])


@app.command("example")
def example_command(
    out: Annotated[
        Path, typer.Option("--out", help="Folder to write the example files to.")
    ] = Path("examples"),
    force: Annotated[bool, typer.Option("--force", help="Overwrite files that exist.")] = False,
) -> None:
    """Write the synthetic example labels and verdicts, so you can try ``validate``."""
    if out.exists() and not out.is_dir():
        _fail(f"{out} is a file; give --out a folder, for example --out examples.")
    taken = [name for name in EXAMPLE_FILES if (out / name).exists()]
    if taken and not force:
        _fail(
            f"{', '.join(taken)} already exist in {out}; use --force to overwrite them "
            "or choose another folder with --out."
        )
    out.mkdir(parents=True, exist_ok=True)
    source = example_source()
    for name in EXAMPLE_FILES:
        (out / name).write_bytes((source / name).read_bytes())
        typer.echo(f"wrote {out / name}")
    typer.echo(
        f"Try: judge-checker validate --labels {out / 'labels.jsonl'} "
        f"--verdicts {out / 'verdicts.jsonl'}"
    )


@app.command("validate")
def validate_command(
    labels: Annotated[Path, typer.Option("--labels", help="Human labels (.jsonl or .csv).")],
    verdicts: Annotated[
        Path | None, typer.Option("--verdicts", help="Judge verdicts (.jsonl or .csv).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Directory for the files --format names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md, badge.")] = "md",
    seed: Annotated[int, typer.Option("--seed", help="Seed for the bootstrap.")] = 0,
    ci: Annotated[float, typer.Option("--ci", help="Confidence level.")] = 0.95,
    bootstrap: Annotated[
        int | None,
        typer.Option(
            "--bootstrap",
            help="Bootstrap resamples (default: 0 for binary, 1000 for alpha on other scales).",
        ),
    ] = None,
    scale: Annotated[
        str | None,
        typer.Option(
            "--scale",
            help="Label scale: binary, ordinal, nominal or pairwise (default binary; with "
            "--judge, the judge's kind).",
        ),
    ] = None,
    levels: Annotated[
        str | None, typer.Option("--levels", help="Ordinal scale as MIN-MAX, such as 1-5.")
    ] = None,
    annotator: Annotated[
        str | None,
        typer.Option(
            "--annotator", help="Compare with one annotator (default: the consensus of all)."
        ),
    ] = None,
    combine: Annotated[
        str,
        typer.Option(
            "--combine", help="How several annotators become one label: majority or unanimous."
        ),
    ] = "majority",
    min_labels: Annotated[
        int, typer.Option("--min-labels", help="Exclude items with fewer labels than this.")
    ] = 1,
    judge_id: Annotated[str | None, typer.Option("--judge-id", help="Name for the judge.")] = None,
    fail_under_kappa: Annotated[
        float | None,
        typer.Option(
            "--fail-under-kappa",
            help="Exit 1 if kappa (quadratic weighted for ordinal) is below this.",
        ),
    ] = None,
    judge: Annotated[
        Path | None,
        typer.Option("--judge", help="Run the LLM judge in this judge.yaml instead of --verdicts."),
    ] = None,
    runs: Annotated[int, typer.Option("--runs", help="Runs per item (with --judge).")] = 1,
    max_calls: Annotated[
        int | None, typer.Option("--max-calls", help="Stop before making more model calls.")
    ] = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Do not read or write the verdict cache.")
    ] = False,
    cache_dir: Annotated[
        Path | None, typer.Option("--cache-dir", help="Folder for the verdict cache.")
    ] = None,
    fail_over_flip_rate: Annotated[
        float | None,
        typer.Option("--fail-over-flip-rate", help="Exit 1 if the flip rate is above this."),
    ] = None,
) -> None:
    """Compare a judge with human labels and write a judge card.

    Give the judge's existing verdicts with --verdicts, or run an LLM judge with --judge.
    Exit codes: 0 ok, 1 a gate failed, 2 usage or input error.
    """
    if verdicts is not None and judge is not None:
        _fail("give --verdicts or --judge, not both")
    if verdicts is None and judge is None:
        _fail("give the judge's verdicts with --verdicts, or a judge.yaml to run with --judge")
    if judge is None and (
        runs != 1
        or max_calls is not None
        or no_cache
        or cache_dir is not None
        or fail_over_flip_rate is not None
    ):
        _fail("--runs, --max-calls, --no-cache, --cache-dir and --fail-over-flip-rate need --judge")
    if judge is not None and levels is not None:
        _fail(
            f"--levels does not apply with --judge: the scale comes from the judge; set "
            f"levels: [MIN, MAX] in {judge.name}"
        )
    if judge is not None:
        _live(
            labels=labels, judge_path=judge, test=None, runs=runs, out=out, fmt=fmt, seed=seed,
            ci=ci, bootstrap=bootstrap, scale=scale, annotator=annotator, combine=combine,
            min_labels=min_labels, max_calls=max_calls, no_cache=no_cache, cache_dir=cache_dir,
            min_youden=0.2, target_half_width=0.05, fail_under_kappa=fail_under_kappa,
            fail_over_flip_rate=fail_over_flip_rate,
        )  # fmt: skip
        return
    assert verdicts is not None
    scale = scale or "binary"
    formats = _parse_formats(fmt)
    if scale not in _SCALES:
        _fail(f"unknown --scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if combine not in ("majority", "unanimous"):
        _fail(f"unknown --combine {combine!r}; use majority or unanimous")
    declared_levels = None if levels is None else _parse_levels(levels, scale)
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md|badge")
    try:
        card = validate(
            labels,
            verdicts,
            scale=scale,  # type: ignore[arg-type]
            levels=declared_levels,
            annotator=annotator,
            combine=combine,  # type: ignore[arg-type]
            min_labels=min_labels,
            judge_id=judge_id,
            ci=ci,
            bootstrap=bootstrap,
            seed=seed,
            fail_under_kappa=fail_under_kappa,
        )
        _write(card, out, formats)
    except InputError as exc:
        _fail(str(exc))
    except Exception as exc:  # exit code 1 is reserved for failed gates
        _fail(f"unexpected {type(exc).__name__}: {exc}")
    _check_gates(card)


def _write(
    card: JudgeCard | ReliabilityCard | ComparisonCard, out: Path | None, formats: list[str]
) -> None:
    rendered = {"json": card.to_json, "md": card.to_markdown}
    if isinstance(card, JudgeCard):
        rendered["badge"] = card.to_badge
    if out is None:
        typer.echo(rendered[formats[0]](), nl=False)
        return
    try:
        out.mkdir(parents=True, exist_ok=True)
        for name in formats:
            path = out / _FORMATS[name]
            path.write_text(rendered[name](), encoding="utf-8")
            typer.echo(f"Wrote {path}", err=True)
    except OSError as exc:
        raise InputError(f"cannot write to --out {out}: {exc.strerror or exc}") from exc


def _check_gates(card: JudgeCard | ComparisonCard) -> None:
    for gate in card.gates:
        if not gate.passed:
            observed = "undefined" if math.isnan(gate.value) else f"{gate.value:.3f}"
            typer.echo(f"Gate failed: {gate.name} (observed {observed})", err=True)
    if not card.gates_passed:
        raise typer.Exit(1)


def _plan_line(judge: LLMJudge, what: str, total: int, cached: int) -> str:
    """Describe the calls a run needs before it starts."""
    to_fetch = total - cached
    return (
        f"judge {judge.id} ({judge.model}), {what}: {total} verdicts needed, {cached} cached, "
        f"{to_fetch} to fetch (at most {to_fetch * _ATTEMPTS} calls, as an unreadable reply is "
        "asked again once)"
    )


@contextmanager
def _cli_cache(
    no_cache: bool, cache_dir: Path | None
) -> Iterator[VerdictCache | None | Literal["default"]]:
    if no_cache:
        yield None
    elif cache_dir is None:
        yield "default"
    else:
        with VerdictCache(cache_dir / "verdicts.sqlite") as cache:
            yield cache


def _live(
    *,
    labels: Path,
    judge_path: Path,
    test: Path | None,
    runs: int,
    out: Path | None,
    fmt: str,
    seed: int,
    ci: float,
    bootstrap: int | None,
    scale: str | None,
    annotator: str | None,
    combine: str,
    min_labels: int,
    max_calls: int | None,
    no_cache: bool,
    cache_dir: Path | None,
    min_youden: float,
    target_half_width: float,
    fail_under_kappa: float | None,
    fail_over_flip_rate: float | None,
) -> None:
    """Run a judge.yaml on the labelled (and test) items and write the card."""
    formats = _parse_formats(fmt)
    if scale is not None and scale not in _SCALES:
        _fail(f"unknown --scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if combine not in ("majority", "unanimous"):
        _fail(f"unknown --combine {combine!r}; use majority or unanimous")
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md|badge")
    if no_cache and cache_dir is not None:
        _fail("give --no-cache or --cache-dir, not both")
    if runs < 1:
        _fail(f"--runs {runs} must be at least 1")
    try:
        judge = load_judge(judge_path)
        with _cli_cache(no_cache, cache_dir) as cache:
            if scale is not None and scale != judge.kind:
                raise InputError(
                    f"the judge {judge.id!r} gives {judge.kind} labels but --scale is {scale}; "
                    f"use --scale {judge.kind} or change kind in {judge_path.name}"
                )
            items = load_labels(labels, kind=scale or judge.kind).items
            test_items = load_items(test) if test is not None else []
            before = judge.calls_made
            for what, these, n_runs in (("labelled", items, runs), ("test", test_items, 1)):
                if these:
                    total, cached = plan_calls(judge, these, runs=n_runs, cache=cache)
                    typer.echo(_plan_line(judge, f"{what} items", total, cached), err=True)
            try:
                card = estimate(
                    labels,
                    judge,
                    test,
                    runs=runs,
                    scale=scale,  # type: ignore[arg-type]
                    annotator=annotator,
                    combine=combine,  # type: ignore[arg-type]
                    min_labels=min_labels,
                    ci=ci,
                    bootstrap=bootstrap,
                    seed=seed,
                    min_youden=min_youden,
                    target_half_width=target_half_width,
                    max_calls=max_calls,
                    cache=cache,
                    fail_under_kappa=fail_under_kappa,
                    fail_over_flip_rate=fail_over_flip_rate,
                )
            finally:
                typer.echo(f"made {judge.calls_made - before} model calls", err=True)
        _write(card, out, formats)
    except (InputError, JudgeError) as exc:
        _fail(str(exc))
    except typer.Exit:
        raise
    except Exception as exc:  # exit code 1 is reserved for failed gates
        _fail(f"unexpected {type(exc).__name__}: {exc}")
    _check_gates(card)


@app.command("estimate")
def estimate_command(
    labels: Annotated[
        Path, typer.Option("--labels", help="Human labels with item text (.jsonl or .csv).")
    ],
    judge: Annotated[Path, typer.Option("--judge", help="The judge.yaml to run.")],
    test: Annotated[
        Path | None,
        typer.Option("--test", help="Items to estimate the pass rate on (id, output; no labels)."),
    ] = None,
    runs: Annotated[int, typer.Option("--runs", help="Runs per labelled item.")] = 1,
    out: Annotated[
        Path | None, typer.Option("--out", help="Directory for the files --format names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md, badge.")] = "md",
    seed: Annotated[int, typer.Option("--seed", help="Seed for the bootstrap.")] = 0,
    ci: Annotated[float, typer.Option("--ci", help="Confidence level.")] = 0.95,
    bootstrap: Annotated[
        int | None, typer.Option("--bootstrap", help="Bootstrap resamples.")
    ] = None,
    scale: Annotated[
        str | None,
        typer.Option(
            "--scale", help="Label scale (default: the judge's kind; correction needs binary)."
        ),
    ] = None,
    annotator: Annotated[
        str | None,
        typer.Option("--annotator", help="Compare with one annotator (default: the consensus)."),
    ] = None,
    combine: Annotated[
        str, typer.Option("--combine", help="majority or unanimous, for several annotators.")
    ] = "majority",
    min_labels: Annotated[
        int, typer.Option("--min-labels", help="Exclude items with fewer labels than this.")
    ] = 1,
    max_calls: Annotated[
        int | None, typer.Option("--max-calls", help="Stop before making more model calls.")
    ] = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Do not read or write the verdict cache.")
    ] = False,
    cache_dir: Annotated[
        Path | None, typer.Option("--cache-dir", help="Folder for the verdict cache.")
    ] = None,
    min_youden: Annotated[
        float,
        typer.Option("--min-youden", help="Below this Youden's J the estimate is unreliable."),
    ] = 0.2,
    target_half_width: Annotated[
        float,
        typer.Option("--target-half-width", help="Half-width the label budget aims for."),
    ] = 0.05,
    fail_under_kappa: Annotated[
        float | None, typer.Option("--fail-under-kappa", help="Exit 1 if kappa is below this.")
    ] = None,
    fail_over_flip_rate: Annotated[
        float | None,
        typer.Option("--fail-over-flip-rate", help="Exit 1 if the flip rate is above this."),
    ] = None,
) -> None:
    """Run an LLM judge, check it against human labels and correct its pass rate on --test.

    Exit codes: 0 ok, 1 a gate failed, 2 usage, input or judge error (including --max-calls).
    """
    _live(
        labels=labels, judge_path=judge, test=test, runs=runs, out=out, fmt=fmt, seed=seed,
        ci=ci, bootstrap=bootstrap, scale=scale, annotator=annotator, combine=combine,
        min_labels=min_labels, max_calls=max_calls, no_cache=no_cache, cache_dir=cache_dir,
        min_youden=min_youden, target_half_width=target_half_width,
        fail_under_kappa=fail_under_kappa, fail_over_flip_rate=fail_over_flip_rate,
    )  # fmt: skip


@app.command("probe")
def probe_command(
    labels: Annotated[
        Path, typer.Option("--labels", help="Human labels with item text (.jsonl or .csv).")
    ],
    judge: Annotated[Path, typer.Option("--judge", help="The judge.yaml to run.")],
    probes: Annotated[
        str | None,
        typer.Option(
            "--probes",
            help="Comma list of position, length, self-preference (default: every probe that "
            "applies).",
        ),
    ] = None,
    pad: Annotated[
        float, typer.Option("--pad", help="Length probe: filler to add, as a share of words.")
    ] = 0.25,
    generator_field: Annotated[
        str,
        typer.Option("--generator-field", help="Self-preference: the column naming each model."),
    ] = "generator",
    judge_family: Annotated[
        str | None,
        typer.Option("--judge-family", help="Self-preference: the judge's model family."),
    ] = None,
    runs: Annotated[
        int, typer.Option("--runs", help="Runs per labelled item (2 or more: noise floor).")
    ] = 1,
    out: Annotated[
        Path | None, typer.Option("--out", help="Directory for the files --format names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md, badge.")] = "md",
    seed: Annotated[int, typer.Option("--seed", help="Seed for padding and bootstraps.")] = 0,
    ci: Annotated[float, typer.Option("--ci", help="Confidence level.")] = 0.95,
    bootstrap: Annotated[
        int | None, typer.Option("--bootstrap", help="Bootstrap resamples.")
    ] = None,
    scale: Annotated[
        str | None, typer.Option("--scale", help="Label scale (default: the judge's kind).")
    ] = None,
    annotator: Annotated[
        str | None,
        typer.Option("--annotator", help="Compare with one annotator (default: the consensus)."),
    ] = None,
    combine: Annotated[
        str, typer.Option("--combine", help="majority or unanimous, for several annotators.")
    ] = "majority",
    min_labels: Annotated[
        int, typer.Option("--min-labels", help="Exclude items with fewer labels than this.")
    ] = 1,
    max_calls: Annotated[
        int | None, typer.Option("--max-calls", help="Stop before making more model calls.")
    ] = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Do not read or write the verdict cache.")
    ] = False,
    cache_dir: Annotated[
        Path | None, typer.Option("--cache-dir", help="Folder for the verdict cache.")
    ] = None,
    fail_under_kappa: Annotated[
        float | None, typer.Option("--fail-under-kappa", help="Exit 1 if kappa is below this.")
    ] = None,
    fail_over_bias: Annotated[
        float | None,
        typer.Option("--fail-over-bias", help="Exit 1 if any probe's headline is above this."),
    ] = None,
) -> None:
    """Run bias probes (position, length, self-preference) on an LLM judge.

    Exit codes: 0 ok, 1 a gate failed, 2 usage, input or judge error (including --max-calls).
    """
    formats = _parse_formats(fmt)
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md|badge")
    if scale is not None and scale not in _SCALES:
        _fail(f"unknown --scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if no_cache and cache_dir is not None:
        _fail("give --no-cache or --cache-dir, not both")
    names = None
    if probes is not None:
        names = [name.strip() for name in probes.split(",") if name.strip()]
    try:
        loaded = load_judge(judge)
        if scale is not None and scale != loaded.kind:
            raise InputError(
                f"the judge {loaded.id!r} gives {loaded.kind} labels but --scale is {scale}; "
                f"use --scale {loaded.kind} or change kind in {judge.name}"
            )
        with _cli_cache(no_cache, cache_dir) as cache:
            before = loaded.calls_made
            try:
                card = probe(
                    labels,
                    loaded,
                    probes=names,
                    pad=pad,
                    generator_field=generator_field,
                    judge_family=judge_family,
                    runs=runs,
                    scale=scale,  # type: ignore[arg-type]
                    annotator=annotator,
                    combine=combine,  # type: ignore[arg-type]
                    min_labels=min_labels,
                    ci=ci,
                    bootstrap=bootstrap,
                    seed=seed,
                    max_calls=max_calls,
                    cache=cache,
                    fail_under_kappa=fail_under_kappa,
                    fail_over_bias=fail_over_bias,
                    on_plan=lambda what, total, cached: typer.echo(
                        _plan_line(loaded, what, total, cached), err=True
                    ),
                )
            finally:
                if loaded.calls_made != before:
                    typer.echo(f"made {loaded.calls_made - before} model calls", err=True)
        _write(card, out, formats)
    except (InputError, JudgeError) as exc:
        _fail(str(exc))
    except typer.Exit:
        raise
    except Exception as exc:  # exit code 1 is reserved for failed gates
        _fail(f"unexpected {type(exc).__name__}: {exc}")
    _check_gates(card)


@app.command("compare")
def compare_command(
    labels: Annotated[Path, typer.Option("--labels", help="Human labels (.jsonl or .csv).")],
    verdicts: Annotated[
        Path | None,
        typer.Option("--verdicts", help="One verdicts file holding both judges in judge_id."),
    ] = None,
    verdicts_a: Annotated[
        Path | None,
        typer.Option("--verdicts-a", help="Judge A verdicts (.jsonl or .csv)."),
    ] = None,
    verdicts_b: Annotated[
        Path | None,
        typer.Option("--verdicts-b", help="Judge B verdicts (.jsonl or .csv)."),
    ] = None,
    judge_a: Annotated[
        str | None, typer.Option("--judge-a", help="Judge A id (or display name).")
    ] = None,
    judge_b: Annotated[
        str | None, typer.Option("--judge-b", help="Judge B id (or display name).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Directory for card.json / card.md.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md.")] = "md",
    seed: Annotated[int, typer.Option("--seed", help="Seed for the paired bootstrap.")] = 0,
    ci: Annotated[float, typer.Option("--ci", help="Confidence level.")] = 0.95,
    bootstrap: Annotated[
        int,
        typer.Option(
            "--bootstrap",
            help="Paired bootstrap resamples for kappa/alpha differences (0 omits intervals).",
        ),
    ] = 1000,
    scale: Annotated[
        str,
        typer.Option("--scale", help="Label scale: binary, ordinal, nominal or pairwise."),
    ] = "binary",
    levels: Annotated[
        str | None, typer.Option("--levels", help="Ordinal scale as MIN-MAX, such as 1-5.")
    ] = None,
    annotator: Annotated[
        str | None,
        typer.Option(
            "--annotator", help="Compare with one annotator (default: the consensus of all)."
        ),
    ] = None,
    combine: Annotated[
        str,
        typer.Option(
            "--combine", help="How several annotators become one label: majority or unanimous."
        ),
    ] = "majority",
    min_labels: Annotated[
        int, typer.Option("--min-labels", help="Exclude items with fewer labels than this.")
    ] = 1,
    fail_under_delta_kappa: Annotated[
        float | None,
        typer.Option(
            "--fail-under-delta-kappa",
            help="Exit 1 if delta kappa (Judge B minus Judge A) is below this.",
        ),
    ] = None,
) -> None:
    """Compare two judges evaluated on the same human-labelled items (B minus A).

    Give two verdict files with --verdicts-a and --verdicts-b, or one multi-judge file
    with --verdicts. Exit codes: 0 ok, 1 a gate failed, 2 usage or input error.

    Examples
    --------
    >>> from typer.testing import CliRunner
    >>> CliRunner().invoke(app, ["compare", "--help"]).exit_code
    0
    """
    if verdicts is not None and (verdicts_a is not None or verdicts_b is not None):
        _fail("give either --verdicts or --verdicts-a and --verdicts-b, not both")
    if verdicts is None and (verdicts_a is None or verdicts_b is None):
        _fail("give --verdicts-a and --verdicts-b, or one multi-judge file with --verdicts")
    formats = _parse_formats(fmt, _RELIABILITY_FORMATS)
    if scale not in _SCALES:
        _fail(f"unknown --scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if combine not in ("majority", "unanimous"):
        _fail(f"unknown --combine {combine!r}; use majority or unanimous")
    declared_levels = None if levels is None else _parse_levels(levels, scale)
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md")
    first_verdicts = verdicts if verdicts is not None else verdicts_a
    second_verdicts = None if verdicts is not None else verdicts_b
    assert first_verdicts is not None
    try:
        card = compare_judges(
            labels,
            first_verdicts,
            second_verdicts,
            judge_a=judge_a,
            judge_b=judge_b,
            scale=scale,  # type: ignore[arg-type]
            levels=declared_levels,
            annotator=annotator,
            combine=combine,  # type: ignore[arg-type]
            min_labels=min_labels,
            ci=ci,
            bootstrap=bootstrap,
            seed=seed,
            fail_under_delta_kappa=fail_under_delta_kappa,
        )
        _write(card, out, formats)
    except InputError as exc:
        _fail(str(exc))
    except Exception as exc:  # exit code 1 is reserved for failed gates
        _fail(f"unexpected {type(exc).__name__}: {exc}")
    _check_gates(card)


@app.command("reliability")
def reliability_command(
    trials: Annotated[Path, typer.Option(help="One id,label row per trial (.jsonl or .csv).")],
    k: Annotated[
        int, typer.Option("--k", help="k in pass@k and pass^k. Every task needs at least k trials.")
    ],
    out: Annotated[Path | None, typer.Option(help="Directory for card.json / card.md.")] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md.")] = "md",
    seed: int = 0,
    ci: float = 0.95,
    bootstrap: int = 1000,
) -> None:
    """Measure agent reliability from repeated binary trials.

    Examples
    --------
    >>> from typer.testing import CliRunner
    >>> CliRunner().invoke(app, ["reliability", "--help"]).exit_code
    0
    """
    formats = _parse_formats(fmt, _RELIABILITY_FORMATS)
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md")
    try:
        card = check_reliability(load_trials(trials), k=k, bootstrap=bootstrap, seed=seed, ci=ci)
        _write(card, out, formats)
    except InputError as exc:
        _fail(str(exc))


def _read_card(path: Path) -> JudgeCard | ReliabilityCard | ComparisonCard:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise InputError(f"{path}: invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise InputError(f"{path}: expected a JSON object")
    if data.get("schema_version") != "1":
        raise InputError(f'{path}: expected schema_version "1", got {data.get("schema_version")!r}')

    try:
        if "card_type" not in data:
            return JudgeCard.model_validate(data)
        if data["card_type"] == "reliability":
            return ReliabilityCard.model_validate(data)
        if data["card_type"] == "comparison":
            return ComparisonCard.model_validate(data)
        raise InputError(f"{path}: unknown card_type {data['card_type']!r}")
    except ValidationError as exc:
        # A broken rule (such as a confusion matrix of the wrong size) says more than the
        # "field missing" errors from the other agreement type it was also tried against.
        errors = exc.errors()
        error = next((e for e in errors if e["type"] == "value_error"), errors[0])
        field = ".".join(map(str, error["loc"]))
        raise InputError(f"{path}: invalid card at {field}: {error['msg']}") from exc


@app.command("report")
def report_command(
    card: Annotated[Path, typer.Argument(help="Saved judge, comparison or reliability card JSON.")],
    fmt: Annotated[str, typer.Option("--format", help="md, html or badge.")] = "md",
) -> None:
    """Print a saved card without rerunning the evaluation.

    Examples
    --------
    >>> from typer.testing import CliRunner
    >>> CliRunner().invoke(app, ["report", "--help"]).exit_code
    0
    """
    if fmt not in ("md", "html", "badge"):
        _fail("choose --format md, --format html or --format badge")
    try:
        saved = _read_card(card)
        if fmt == "badge":
            if not isinstance(saved, JudgeCard):
                raise InputError(
                    f"{card}: a badge needs a judge card, not a {saved.card_type} card"
                )
            typer.echo(saved.to_badge(), nl=False)
        elif fmt == "html":
            typer.echo(saved.to_html(), nl=False)
        else:
            typer.echo(saved.to_markdown(), nl=False)
    except InputError as exc:
        _fail(str(exc))
