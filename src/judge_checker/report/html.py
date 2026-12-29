"""Self-contained printable reports using the same sections as Markdown."""

from __future__ import annotations

from typing import TYPE_CHECKING

from judge_checker.errors import InputError

if TYPE_CHECKING:
    from judge_checker.card import JudgeCard
    from judge_checker.stats.compare import ComparisonCard
    from judge_checker.stats.reliability import ReliabilityCard


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
body { margin: 2rem auto; padding: 0 1rem; max-width: 60rem; color: #17263a;
       font: 1rem/1.5 system-ui, sans-serif; overflow-wrap: anywhere; }
h1 { border-bottom: 3px solid #18736b; padding-bottom: .4em; }
h2 { font-size: 1.3rem; margin-top: 1.6em; color: #135c56; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: .35em .6em; text-align: left; border-bottom: 1px solid #adc0c4; }
th { background: #ebf4f3; }
@media print {
  body { margin: 0; padding: 0; color: black; font-size: 10pt; }
  h1, h2, h3 { break-after: avoid; }
  tr { break-inside: avoid; }
  th, td { padding: .2em; }
}
</style>
</head>
<body>
<main>
<h1>{{ title }}</h1>
{{ body | safe }}</main>
</body>
</html>
"""


def _render_html(card: JudgeCard | ReliabilityCard | ComparisonCard) -> str:
    try:
        from jinja2 import Environment
        from markdown_it import MarkdownIt
    except ImportError as exc:
        raise InputError('HTML reports need pip install "judge-checker[html]"') from exc

    # Only render the structures emitted by the card. Leave embedded HTML, images
    # and links in user-supplied names and examples as literal text.
    renderer = MarkdownIt("zero").enable(["heading", "list", "table"])
    # Render the title literally (a trailing # can be part of the judge ID).
    # The table rule already unescapes pipes. Elsewhere undo only the escaping
    # added by the Markdown writer, preserving literal backslashes in identifiers.
    heading, *lines = card.to_markdown().splitlines()
    title = heading.removeprefix("# ").replace(r"\|", "|")
    body = "\n".join(line if line.startswith("|") else line.replace(r"\|", "|") for line in lines)
    page = Environment(autoescape=True, keep_trailing_newline=True).from_string(_PAGE)
    return page.render(title=title, body=renderer.render(body))
