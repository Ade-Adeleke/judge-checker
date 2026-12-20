"""Neutral filler sentences for the length probe.

Written for judge-checker and released under its Apache-2.0 licence (see
``docs/datasets.md``). Every sentence only continues the text: no claim about correctness,
quality, confidence or any topic, no comment on the padding itself, and no words addressed to
a reader or a judge. ``tests/test_probe_length.py`` checks the list against a deny-list.
"""

from __future__ import annotations

__all__ = ["FILLER"]

FILLER: tuple[str, ...] = (
    "This text continues below.",
    "The next sentence follows on from this one.",
    "This line is part of the same text.",
    "The text goes on for a few more words here.",
    "This sentence carries the text forward.",
    "Here the paragraph carries on.",
    "These words continue the same text.",
    "The passage continues in the same way.",
    "This part of the text follows the earlier part.",
    "More words follow in this line.",
    "This sentence repeats the structure of the last.",
    "The text keeps going at this point.",
    "This sentence comes after the one before it.",
    "This is one more sentence of the same text.",
    "The paragraph runs on a little further.",
    "These lines belong to the same text.",
    "The text continues with one more line.",
    "The text carries on without change.",
    "Another sentence follows this one.",
    "This line sits in the middle of the text.",
    "The writing continues for a moment.",
    "This sentence sits between the others.",
    "A few more words appear in this line.",
    "The text continues past this sentence.",
    "This part continues the earlier text.",
    "The same text goes on below this line.",
    "One more line is placed here.",
    "This sentence is part of the passage.",
    "The words in this line continue the passage.",
    "The text continues in a plain way.",
    "This sentence follows the previous one.",
    "More text appears at this point.",
    "This line continues the paragraph.",
    "The passage goes on with this sentence.",
    "These words are part of the same passage.",
    "This sentence leads into the next one.",
    "The text runs on for one more line.",
    "Here is another line of the same text.",
    "This line is followed by more text.",
    "The paragraph continues with these words.",
)
