"""Verify frozen model bytes and all 10,000 validation scores with the Rust engine."""
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "engine/target/release/examples" / ("learn.exe" if sys.platform == "win32" else "learn")
BASELINES = (
    ("desktop/src-tauri/b3align-s101-V68.bin", False,
     "5a6c04e2475ae4e36df8a706e58ec841271c674126706993783f1f9092f67f6b",
     "c63357bbafbf34c2c30d202e61df44439ac41d0e5aac183d79201da99f8475a8"),
    ("models/zero-roll-s101-V74.bin", True,
     "10ade2a7da5b95f39890adad44c15976c406de973374b912807db48623fb69fa",
     "1f38b6e447bcfaab494b5cd878560236f0a32b42863c6d968db389d2e119bdb7"),
)


def main():
    with TemporaryDirectory(dir=ROOT / "engine/target") as tmp:
        for path, zero, weights_hash, scores_hash in BASELINES:
            model = ROOT / path
            if hashlib.sha256(model.read_bytes()).hexdigest() != weights_hash:
                raise ValueError(f"Weight mismatch: {model}")
            prefix = Path(tmp) / model.stem
            cmd = [EXE, model, prefix, "9000000", "10000", "0", "6", "eval"]
            if zero:
                cmd.append("--zero-roll")
            meta = json.loads(subprocess.check_output(cmd))
            raw = prefix.with_suffix(".scores").read_bytes()
            if (meta["rules"] != "solo/v1" or meta["zero_roll"] != zero
                    or hashlib.sha256(raw).hexdigest() != scores_hash):
                raise ValueError(f"Validation mismatch: {model}")
            scores = struct.unpack("<10000H", raw)
            print(f"{model.name}: {sum(scores)/len(scores):.4f} ({len(scores)} games)")


if __name__ == "__main__":
    main()
