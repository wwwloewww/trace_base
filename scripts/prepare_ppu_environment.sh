#!/usr/bin/env bash
# Independent project venv; inherit the immutable official PPU backend explicitly.
set -euo pipefail
cd "$(dirname "$0")/.."
test ! -e .venv
mkdir -p work/platform
"$TRACE_PLATFORM_PYTHON" scripts/runtime_identity.py > work/platform/system-before.json
"$TRACE_UV_BIN" venv --python "$TRACE_PLATFORM_PYTHON" --system-site-packages .venv
.venv/bin/python - <<'PY'
import json, pathlib, site, sys
import torch, transformers, pydantic
root = pathlib.Path.cwd()
assert pathlib.Path(sys.prefix).resolve() == (root / '.venv').resolve()
assert sys.prefix != sys.base_prefix
assert torch.__version__.split('+')[0] == '2.10.0'
assert transformers.__version__ == '5.2.0'
assert torch.cuda.is_available() and 'ZW810E' in torch.cuda.get_device_name(0)
assert int(pydantic.__version__.split('.')[0]) == 2
target = next(pathlib.Path(p) for p in site.getsitepackages() if pathlib.Path(p).is_relative_to(root / '.venv'))
(target / 'trace_base_source.pth').write_text(str(root / 'src') + '\n')
PY
if [[ "${1:-}" == '--benchmark' ]]; then
  .venv/bin/python - <<'PY'
import importlib.metadata, pathlib, tomllib
root = pathlib.Path.cwd()
source = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['uv']['sources']['tau2']
(root / 'work/platform/benchmark-requirement.txt').write_text('tau2 @ git+' + source['git'] + '@' + source['rev'] + '\n')
(root / 'work/platform/vendor-constraints.txt').write_text(''.join(
    name + '==' + importlib.metadata.version(name) + '\n'
    for name in ('torch', 'transformers', 'safetensors', 'tokenizers',
                 'numpy', 'scipy', 'scikit-learn')))
PY
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1
  for attempt in 1 2 3; do
    if "$TRACE_UV_BIN" pip install --python .venv/bin/python \
        -c work/platform/vendor-constraints.txt -r work/platform/benchmark-requirement.txt; then
      break
    fi
    if [[ "$attempt" == 3 ]]; then exit 1; fi
    sleep 5
  done
  .venv/bin/python - <<'PY'
import importlib.metadata, pathlib
for line in pathlib.Path('work/platform/vendor-constraints.txt').read_text().splitlines():
    name, version = line.split('==')
    assert importlib.metadata.version(name) == version, 'vendor dependency changed: ' + name
# Exercise inherited binary extensions before downloading model assets.
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_curve
from transformers import AutoTokenizer, AutoModelForCausalLM
assert csr_matrix([[1.0]]).sum() == 1.0
PY
elif [[ -n "${1:-}" ]]; then
  echo 'Expected --benchmark or no argument' >&2; exit 1
fi
"$TRACE_PLATFORM_PYTHON" scripts/runtime_identity.py > work/platform/system-after.json
cmp work/platform/system-before.json work/platform/system-after.json
.venv/bin/python scripts/runtime_identity.py > work/platform/project-runtime.json
