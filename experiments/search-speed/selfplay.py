from bench import root, lab, ext, build
from pathlib import Path
import tempfile, subprocess, json, hashlib

for name in ("before", "after"):
    build(root / "engine", name, "learn")
out = Path(tempfile.mkdtemp(dir=lab, prefix="samples-"))
seconds = {"before": 0, "after": 0}
for i in range(4):
    for name in list(seconds)[:: 1 - 2 * (i % 2)]:
        prefix = out / f"{i}-{name}"
        raw = subprocess.check_output(
            [
                lab / ("learn-" + name + ext),
                root / "models/zero-roll-s101-V74.bin",
                prefix,
                str(2200000000 + 32 * i),
                "32",
                "50",
                "8",
                "train-deviate",
                "40",
                "--one-roll",
                "50000",
                str(3200000000 + 32 * i),
                "--int16",
            ],
            text=True,
        )
        meta = json.loads(raw)
        seconds[name] += meta["seconds"]
        prefix.with_suffix(".json").write_text(raw)
        print(i, name, meta["seconds"], meta["recorded"], meta["decisions"], flush=True)
    for suffix in ["rows", "scores"]:
        a, b = [(out / f"{i}-{name}.{suffix}").read_bytes() for name in seconds]
        assert a and a == b
        print(i, suffix, len(a), hashlib.sha256(a).hexdigest())
for k, t in seconds.items():
    print(k, t, 128 / t)
