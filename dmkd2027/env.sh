# Source this file (bash) before running any script: it sets the roots the code reads.
#   export DCH_DATA=/path/to/data   # features and labels, layout in README.md
#   source dmkd2027/env.sh
_dch_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DCH_WORK="${DCH_WORK:-$_dch_here}"                       # this folder (scripts write their outputs below it)
export DCH_PCFH_TORCH="${DCH_PCFH_TORCH:-$(dirname "$_dch_here")}"  # repository root: src/ and scripts/diagnostics/
export DCH_PCFH="${DCH_PCFH:-$_dch_here/third_party/PCFH}"     # vendored split helper and ImageNet reference files
if [ -z "${DCH_DATA:-}" ]; then echo "env.sh: set DCH_DATA to the data root first (see README.md)" >&2; fi
unset _dch_here
