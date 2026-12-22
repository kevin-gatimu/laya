"""Split a regenerated checkout into real drift and float noise: classify.py <repo> <out dir> [summary.md]

Goldens recorded on another machine differ in the last digits. A changed JSON file is noise when
every difference is a float within the tolerance the SDK tests use for that field (TOLERANCES).
Anything else (text, integers, keys, lengths, added or deleted files, non-JSON) is real.
Writes real.patch, noise.patch and report.json.
"""
import json
import os
import subprocess
import sys

TOLERANCE = 2e-4  # ProbTolerance / PROB_TOLERANCE
TOLERANCES = {
    "score": 2e-3,  # ScoreTolerance / SCORE_TOLERANCE
    "act_logits": 0.05,  # ShapeSweepTests: values in the thousands, where float32 spacing alone is ~1e-4
    "act_maxdiff": 1e-2,  # meta.json self-check, itself float noise; export_onnx.py fails above 1e-2
}
SLACK = 1e-9  # 0.5002 - 0.5 is a hair over 2e-4 in binary


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def first_difference(old, new, where="$", key=""):
    """The first difference beyond tolerance, or None."""
    if type(old) is not type(new):
        return "%s: %s -> %s" % (where, json.dumps(old)[:80], json.dumps(new)[:80])
    if isinstance(old, dict):
        if list(old) != list(new):  # key order is part of what the goldens record
            return "%s: keys differ" % where
        pairs = [(old[k], new[k], "%s.%s" % (where, k), k) for k in old]
    elif isinstance(old, list):
        if len(old) != len(new):
            return "%s: length %d -> %d" % (where, len(old), len(new))
        pairs = [(a, b, "%s[%d]" % (where, i), key) for i, (a, b) in enumerate(zip(old, new))]
    else:
        if old == new or (old != old and new != new):
            return None
        if isinstance(old, float) and abs(old - new) <= TOLERANCES.get(key, TOLERANCE) + SLACK:
            return None
        return "%s: %s -> %s" % (where, json.dumps(old)[:80], json.dumps(new)[:80])
    return next((d for d in (first_difference(*p) for p in pairs) if d), None)


def reason(status, path, old, new):
    if status != "M":
        return {"A": "added", "D": "deleted"}.get(status, "status " + status)
    if not path.endswith(".json"):
        return "changed (not JSON)"
    try:
        return first_difference(json.loads(old), json.loads(new))
    except ValueError as e:
        return "not comparable: %s" % e


def main():
    repo, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    git(repo, "add", "-A", "--", "laya-dotnet", "laya-rust")
    fields = git(repo, "diff", "--cached", "--no-renames", "--name-status", "-z").decode("utf-8").split("\0")[:-1]
    real, noise = {}, []
    for status, path in zip(fields[::2], fields[1::2]):
        old = git(repo, "show", "HEAD:" + path) if status == "M" else b""
        new = git(repo, "show", ":" + path) if status == "M" else b""
        why = reason(status, path, old, new)
        if why:
            real[path] = why
        else:
            noise.append(path)
    for name, paths in (("real", list(real)), ("noise", noise)):
        patch = git(repo, "diff", "--cached", "--no-renames", "--binary", "--", *paths) if paths else b""
        with open(os.path.join(out, name + ".patch"), "wb") as f:
            f.write(patch)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"sha": git(repo, "rev-parse", "HEAD").decode().strip(), "real": real, "noise": noise}, f, indent=1)
    lines = ["**%d real, %d float noise only**" % (len(real), len(noise)), ""]
    lines += ["- `%s`: %s" % (p, w.replace("`", "'")) for p, w in list(real.items())[:100]]
    text = "\n".join(lines) + "\n"
    print(text)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "a", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
