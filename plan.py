"""Turn targets.txt into the job matrix: plan.py <targets.txt> <repo url> <plan.json>

One target per line: <branch> [dotnet|rust|both] [units]. Units are a comma list of english,
multilingual, typed-decisions, routing and stub (default: all the branch's tool supports).
Each branch is pinned to its commit here, so every job of a run sees the same code.
"""
import json
import os
import subprocess
import sys
import tempfile

CHECKPOINTS = ["english", "multilingual", "typed-decisions"]
UNITS = CHECKPOINTS + ["routing", "stub"]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def regen_args(sdk, unit, tool):
    if unit == "stub":
        return "--stub"
    if unit == "routing":
        return "--checkpoint routing" + (" --checkpoint repr" if sdk == "rust" else "")
    # The goldens come from the fused graph; skip the split export where the tool can.
    return "--checkpoint " + unit + (" --layout fused" if '"--layout"' in tool else "")


def main():
    targets, url, out = sys.argv[1:4]
    cells, seen = [], set()
    with tempfile.TemporaryDirectory() as tmp, open(targets, encoding="utf-8") as f:
        git("init", "-q", tmp)
        for line in f:
            parts = line.split("#")[0].split()
            if not parts:
                continue
            branch = parts[0]
            sdks = parts[1] if len(parts) > 1 else "both"
            wanted = parts[2].split(",") if len(parts) > 2 else None
            if sdks not in ("dotnet", "rust", "both") or set(wanted or []) - set(UNITS):
                sys.exit("bad target line: %r" % line.strip())
            git("-C", tmp, "fetch", "-q", "--depth", "1", url, "refs/heads/" + branch)
            sha = git("-C", tmp, "rev-parse", "FETCH_HEAD").strip()
            for sdk in ["dotnet", "rust"] if sdks == "both" else [sdks]:
                tool = git("-C", tmp, "show", "%s:laya-%s/tools/regen_golden.py" % (sha, sdk))
                has_stub = '"--stub"' in tool
                if wanted and "stub" in wanted and not has_stub:
                    sys.exit("%s: the %s tool has no --stub" % (branch, sdk))
                for unit in wanted or [u for u in UNITS if u != "stub" or has_stub]:
                    if (sha, sdk, unit) in seen:
                        continue
                    seen.add((sha, sdk, unit))
                    cells.append({"branch": branch, "sha": sha, "sdk": sdk, "unit": unit,
                                  "args": regen_args(sdk, unit, tool),
                                  "artifact": "golden-%s-%s-%s" % (sha[:12], sdk, unit)})
    if not 0 < len(cells) <= 256:
        sys.exit("%d jobs planned; a matrix takes 1 to 256" % len(cells))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cells, f, indent=1)
    for c in cells:
        print(c["branch"], c["sha"][:12], c["sdk"], c["args"])
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write("cells=%s\n" % json.dumps(cells))


if __name__ == "__main__":
    main()
