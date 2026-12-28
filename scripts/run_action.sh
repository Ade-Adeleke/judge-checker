#!/usr/bin/env bash
# Run `judge-checker validate` for action.yml. Inputs arrive as JC_* environment variables.
#
# Always exits 0 and writes the real exit code to the exit-code output, so that the action can
# upload the card of a failed gate before its last step fails the job.
# Works with the Bash 3.2 on macOS, where "set -u" rejects an empty array.

card_dir="$(mktemp -d "$RUNNER_TEMP/judge-card.XXXXXX")" || exit 1

finish() { # exit code, kappa
  {
    echo "exit-code=$1"
    echo "kappa=$2"
    echo "card-dir=$card_dir"
  } >> "$GITHUB_OUTPUT"
  exit 0
}

refuse() {
  echo "::error title=judge-checker::$1"
  finish 2 ""
}

# Split args on spaces and newlines, without expanding *, $ or quotes.
extra=()
read -r -d '' -a extra <<< "${JC_ARGS:-}"
for word in "${extra[@]}"; do
  case "$word" in
    --out | --out=* | --format | --format=*)
      refuse "Remove --out and --format from args: the action sets them. The card-dir output says where the card is."
      ;;
  esac
done
if [ -n "${JC_JUDGE:-}" ] && [ -z "${JC_MAX_CALLS:-}" ]; then
  refuse "Set max-calls with judge: it is the most model calls this run may pay for."
fi

command=(validate --labels "${JC_LABELS:-}" --out "$card_dir" --format "json,md,badge")
[ -n "${JC_VERDICTS:-}" ] && command+=(--verdicts "$JC_VERDICTS")
[ -n "${JC_JUDGE:-}" ] && command+=(--judge "$JC_JUDGE")
[ -n "${JC_MAX_CALLS:-}" ] && command+=(--max-calls "$JC_MAX_CALLS")
[ -n "${JC_FAIL_UNDER_KAPPA:-}" ] && command+=(--fail-under-kappa "$JC_FAIL_UNDER_KAPPA")

"$JC_BIN/judge-checker" "${command[@]}" "${extra[@]}"
code=$?

kappa=""
if [ -f "$card_dir/card.md" ]; then
  cat "$card_dir/card.md" >> "$GITHUB_STEP_SUMMARY"
  # The kappa that --fail-under-kappa gates; empty when it is undefined.
  kappa="$("$JC_BIN/python" - "$card_dir/card.json" << 'PY'
import json
import math
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    agreement = json.load(file)["agreement"]
value = (agreement.get("weighted_kappa") or agreement["cohen_kappa"])["value"]
print("" if value is None or math.isnan(value) else value)
PY
)" || exit 1
fi
finish "$code" "$kappa"
