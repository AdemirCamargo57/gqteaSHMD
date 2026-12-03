#!/usr/bin/env bash
# Run pytest with the given arguments. On failure, write pytest's FAILED/ERROR
# summary lines as one GitHub Actions error annotation, so the failing tests
# can be read without a login (the annotations API is public for this
# repository, the job log is not). On success, write the slowest tests as a
# notice annotation, so the time of each step can be read the same way.
set -o pipefail
log="$(mktemp)"
status=0
pytest -rfE --durations=15 "$@" | tee "$log" || status=$?
escape() { sed -e 's/%/%25/g' -e 's/\r/%0D/g' | awk '{printf "%s%%0A", $0}'; }
summary="$(grep -E '^=+ .*(passed|failed|error|deselected|skipped).* =+$' "$log" | tail -n 1 | sed -e 's/^=* //' -e 's/ =*$//')"
if [ "$status" -ne 0 ]; then
    lines="$(grep -E '^(FAILED|ERROR) ' "$log" | head -n 100)"
    message="$(printf '%s\n%s\n' "$summary" "$lines" | escape)"
    echo "::error title=pytest $*::${message}"
else
    durations="$(awk '/^=+ slowest [0-9]+ durations =+$/ {on = 1; next}
                      on && /^=+/ {exit}
                      on && NF {print}' "$log")"
    message="$(printf '%s\n%s\n' "$summary" "$durations" | escape)"
    echo "::notice title=pytest $*::${message}"
fi
rm -f "$log"
exit "$status"
