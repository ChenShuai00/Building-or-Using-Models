"""Run Stata in isolated batch directories. Only derived observations enter Stata."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("prep", "rq1", "rq2", "rq3", "rq4")


def run(project, parts=PARTS):
    command = os.environ.get("STATA_BIN")
    if not command:
        command = next((p for name in ("stata-mp", "stata-se", "stata") if (p := shutil.which(name))), None)
    if not command:
        raise SystemExit("Set STATA_BIN to your Stata 19 executable or use --from-frozen-outputs.")
    libs = os.environ.get("STATA_LIBS", "")
    if libs:
        libs = Path(libs).resolve()
        for lib in ("ftools-2.49.1", "reghdfe-6.12.5"):
            file = libs / lib / "src" / (lib.split("-")[0] + ".ado")
            if not file.is_file():
                raise FileNotFoundError(file)
        libs = libs.as_posix()
    for folder in ("logs", "work", "results/appendix"):
        (project / folder).mkdir(parents=True, exist_ok=True)
    for part in parts:
        if part not in PARTS:
            raise ValueError(part)
        print(f"Stata 19 | {part}", flush=True)
        batch = project / "work" / part
        batch.mkdir(parents=True, exist_ok=True)
        log = project / "logs" / f"{part}.log"
        log.unlink(missing_ok=True)
        args = [(ROOT / "scripts/stata/main.do").as_posix(), ROOT.as_posix(),
                project.as_posix(), part, libs]
        if any(c in value for value in args for c in ('"', '$', chr(96), '\n', '\r')):
            raise ValueError("Choose paths without Stata macro delimiters or double quotes.")
        driver = batch / "driver.do"
        driver.write_text("do " + " ".join(f'"{v}"' for v in args) + "\n", encoding="utf-8")
        options = ["/e"] if os.name == "nt" else ["-b"]
        proc = subprocess.run([command, *options, "do", driver.name], cwd=batch)
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
        if proc.returncode or f"{part.upper()} COMPLETE" not in (line.strip() for line in lines):
            raise RuntimeError(f"Stata {part} failed. Inspect {log} or {batch / 'driver.log'}.")


if __name__ == "__main__":
    run((ROOT / "generated").resolve())
