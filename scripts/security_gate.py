"""Run the same lesson 06 security gate locally and in GitHub Actions."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent.parent
NPM = "npm.cmd" if os.name == "nt" else "npm"
BANDIT = "bandit==1.9.4"
PIP_AUDIT = "pip-audit==2.10.1"


def run(*args, stdout=None):
    print(f"> {' '.join(str(arg) for arg in args)}", flush=True)
    subprocess.run(args, cwd=ROOT, check=True, stdout=stdout)


def main():
    run("gitleaks", "git", "--redact=100", "--log-opts=--all")
    run("gitleaks", "git", "--redact=100", "--staged")
    run("uvx", "--from", BANDIT, "bandit", "-r", "api", "knowledge_core",
        "public_api.py", "public_quota.py")
    with TemporaryDirectory(prefix="lesson06-security-") as name:
        folder = Path(name)
        product = folder / "product.txt"
        tools = folder / "tools.txt"
        tools_input = folder / "tools.in"
        tools_input.write_text(f"{BANDIT}\n{PIP_AUDIT}\n", encoding="utf-8")
        with product.open("wb") as stream:
            run("uv", "export", "--locked", "--no-dev", "--no-hashes",
                "--no-emit-project", "--format", "requirements-txt", stdout=stream)
        run("uv", "pip", "compile", tools_input, "--output-file", tools)
        for lock in (product, tools):
            run("uvx", "--from", PIP_AUDIT, "pip-audit", "--no-deps", "--disable-pip", "-r", lock)
    run(NPM, "--prefix", "frontend", "audit", "--omit=dev")
    run(NPM, "--prefix", "frontend", "audit")
    for pattern in ("test_public*.py", "test_retrieval.py"):
        run(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", pattern)


if __name__ == "__main__":
    main()
