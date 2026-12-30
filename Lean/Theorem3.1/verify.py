"""Build the checked-out Lean project and check the registered axiom reports."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def check_reports(output, expected):
    seen = set()
    for line in output.splitlines():
        match = re.fullmatch(r"'([^']+)' depends on axioms: \[([^\]]*)\]", line.strip())
        if not match:
            if "depends on axioms" in line or "sorry" in line:
                raise ValueError("Unexpected Lean report: " + line)
            continue
        name, raw = match.groups()
        if name in seen:
            raise ValueError("Duplicate report for " + name)
        seen.add(name)
        extra = {a.strip() for a in raw.split(",") if a.strip()} - ALLOWED
        if extra:
            raise ValueError(f"{name} depends on unexpected axioms: {sorted(extra)}")
    if seen != expected:
        raise ValueError(f"Missing: {sorted(expected - seen)}. Unexpected: {sorted(seen - expected)}")


def main():
    register = json.loads((ROOT / "proof_obligations.json").read_text(encoding="utf-8"))
    claims = register["statements"]
    expected = {item["declaration"] for item in claims.values()}
    if len(expected) != 31 or len(claims) != 31 or set(register["modules"][0]["obligations"]) != set(claims):
        raise ValueError("The register must name the 31 distinct audited declarations.")
    for row in claims.values():
        lines = (ROOT / row["source"]).read_text(encoding="utf-8").splitlines()
        if row["declaration"].split(".")[-1] not in lines[row["line"] - 1]:
            raise ValueError("Check the source location for " + row["declaration"])
    subprocess.run(["lake", "env", "lean", "--version"], cwd=ROOT, check=True)
    subprocess.run(["lake", "build"], cwd=ROOT, check=True)
    audit = subprocess.run(["lake", "env", "lean", "Audit.lean"], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    print(audit.stdout, end="")
    audit.check_returncode()
    check_reports(audit.stdout, expected)
    print(f"PASS: {len(expected)} declarations checked. No axioms outside the allowlist.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Verification failed: {exc}")
