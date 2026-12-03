#!/bin/bash
# The policy env: XPolicyLab itself and apexio's inference packages (apexio-peraction serve core + the policy protocol client).
#   APEXIO_ROOT=/path/to/apexio bash install.sh       (in the activated policy env)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
APEXIO_ROOT="${APEXIO_ROOT:?set APEXIO_ROOT to an apexio checkout}"

python -m pip install -e "${XPL_ROOT}"
python -m pip install -e "${APEXIO_ROOT}/packages/apexio" -e "${APEXIO_ROOT}/packages/apexio-peraction"
