#!/usr/bin/env python3
"""Apply/restore the recorded local Turing-only tile workaround, with SHA guards."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import re
from pathlib import Path

ORIGINAL = "8055f9dc80be1727ac9255ac8a2e565ef08e3572325e0b69e170b2249b4b789a"
PATCHED = "6c4a29ec91daca81452aadc96ca48417f917cffbe78177a1a7ea37a44524aafa"
def digest(data): return hashlib.sha256(data).hexdigest()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    assert importlib.metadata.version("vllm") == "0.10.2", "Expected vLLM 0.10.2"
    path = Path(importlib.util.find_spec("vllm").origin).parent / "attention/ops/prefix_prefill.py"
    before = path.read_bytes()
    wanted, expected = (ORIGINAL, PATCHED) if args.restore else (PATCHED, ORIGINAL)
    if digest(before) == wanted:
        print("Already in requested state:", path)
        return
    assert digest(before) == expected, "Different source/build detected; no changes made"
    text = before.decode()
    if args.restore:
        pattern = (r"(?m)^([ \t]*)# HPML_T4_PREFIX_TILE_WORKAROUND\n"
                   r"\1BLOCK_M=32 if IS_TURING else 128,\n"
                   r"\1BLOCK_N=32 if IS_TURING else 64,")
        def replace(m):
            i = m.group(1)
            return f"{i}BLOCK_M=128,\n{i}BLOCK_N=64,"
    else:
        assert "IS_TURING =" in text
        pattern = r"(?m)^([ \t]*)BLOCK_M=128,\n\1BLOCK_N=64,"
        def replace(m):
            i = m.group(1)
            return (f"{i}# HPML_T4_PREFIX_TILE_WORKAROUND\n"
                    f"{i}BLOCK_M=32 if IS_TURING else 128,\n"
                    f"{i}BLOCK_N=32 if IS_TURING else 64,")
    assert len(list(re.finditer(pattern, text))) == 1, "Expected unique source location"
    updated = re.sub(pattern, replace, text, count=1).encode()
    assert digest(updated) == wanted, "Unexpected patch output; no changes made"
    compile(updated.decode(), str(path), "exec")
    backup = path.with_name(path.name + ".before_hpml_tile_change")
    if not backup.exists():
        backup.write_bytes(before)
    path.write_bytes(updated)
    record = {"target": str(path), "before_sha256": digest(before),
              "after_sha256": digest(updated), "restored": args.restore}
    Path("t4_patch_application.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print("Restart vLLM before using this change.")
if __name__ == "__main__": main()
