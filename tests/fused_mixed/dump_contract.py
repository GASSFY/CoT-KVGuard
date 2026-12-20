"""Write the frozen quantizer contract to artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fused_mixed.contracts import discover_quantizer_contract


if __name__ == "__main__":
    out = Path("tests/fused_mixed/artifacts/quantizer_contract.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = discover_quantizer_contract()
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
