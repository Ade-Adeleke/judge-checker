"""Command-line interface: ``judge-checker validate``."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from judge_checker._example_data import EXAMPLE_FILES, example_source
from judge_checker._version import __version__
from judge_checker.api import validate
from judge_checker.errors import InputError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Check whether an LLM judge can be trusted.",
)

_FORMATS = {"json": "card.json", "md": "card.md"}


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


def _parse_formats(text: str) -> list[str]:
    formats: list[str] = []
    for part in text.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in _FORMATS:
            _fail(f"unknown --format {name!r}; use json, md or json,md")
        if name not in formats:
            formats.append(name)
    if not formats:
        _fail("--format is empty; use json, md or json,md")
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
    verdicts: Annotated[Path, typer.Option("--verdicts", help="Judge verdicts (.jsonl or .csv).")],
    out: Annotated[
        Path | None, typer.Option("--out", help="Directory for card.json / card.md.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Comma list of json, md.")] = "md",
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
        str, typer.Option("--scale", help="Label scale: binary, ordinal, nominal or pairwise.")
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
    judge_id: Annotated[str | None, typer.Option("--judge-id", help="Name for the judge.")] = None,
    fail_under_kappa: Annotated[
        float | None,
        typer.Option(
            "--fail-under-kappa",
            help="Exit 1 if kappa (quadratic weighted for ordinal) is below this.",
        ),
    ] = None,
) -> None:
    """Compare a judge's existing verdicts with human labels and write a judge card.

    Exit codes: 0 ok, 1 a gate failed, 2 usage or input error.
    """
    formats = _parse_formats(fmt)
    if scale not in _SCALES:
        _fail(f"unknown --scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if combine not in ("majority", "unanimous"):
        _fail(f"unknown --combine {combine!r}; use majority or unanimous")
    declared_levels = None if levels is None else _parse_levels(levels, scale)
    if out is None and len(formats) > 1:
        _fail("several formats need --out DIR; or choose one with --format json|md")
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
        rendered = {"json": card.to_json, "md": card.to_markdown}
        if out is None:
            typer.echo(rendered[formats[0]](), nl=False)
        else:
            try:
                out.mkdir(parents=True, exist_ok=True)
                for name in formats:
                    path = out / _FORMATS[name]
                    path.write_text(rendered[name](), encoding="utf-8")
                    typer.echo(f"Wrote {path}", err=True)
            except OSError as exc:
                raise InputError(f"cannot write to --out {out}: {exc.strerror or exc}") from exc
    except InputError as exc:
        _fail(str(exc))
    except Exception as exc:  # exit code 1 is reserved for failed gates
        _fail(f"unexpected {type(exc).__name__}: {exc}")
    for gate in card.gates:
        if not gate.passed:
            observed = "undefined" if math.isnan(gate.value) else f"{gate.value:.3f}"
            typer.echo(f"Gate failed: {gate.name} (observed {observed})", err=True)
    if not card.gates_passed:
        raise typer.Exit(1)
