#!/usr/bin/env bash
set -euo pipefail
printf '%s %s %s\n' "$1" "$2" "$3" >> "${SEQUENCE_TEST_TRACE}"
if [[ "${SEQUENCE_TEST_FAIL:-}" == "$1:$3" ]]; then exit 17; fi
