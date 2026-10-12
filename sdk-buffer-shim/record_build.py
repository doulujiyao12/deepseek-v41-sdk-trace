#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

root = Path(__file__).resolve().parent
library = Path(sys.argv[1]).resolve(strict=True)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
data = dict(library=str(library), library_sha256=digest(library),
            source_sha256=digest(root / "buffer_shim.c"),
            build_script_sha256=digest(root / "build.sh"),
            headers={str(p.relative_to(root / "include")): digest(p)
                     for p in sorted((root / "include").rglob("*.h"))},
            compiler=subprocess.check_output(["cc", "--version"], text=True),
            platform=platform.platform(), machine=platform.machine(),
            dynamic_symbols=subprocess.check_output(["nm", "--defined-only", "-D", str(library)], text=True),
            dynamic_tags=subprocess.check_output(["readelf", "-dW", str(library)], text=True),
            cpu_only=True, actual_sdk_hook_tested=False)
(library.parent / "build-manifest.json").write_text(json.dumps(data, indent=2) + "\n")
