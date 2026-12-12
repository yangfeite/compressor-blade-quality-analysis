"""Offline rebuild from the course ZIP, extracting inputs only into a new directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RECORD = "results/reproduction_check.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    package = next(ROOT.glob("Project Slides -*.zip"))
    (ROOT/".work").mkdir(exist_ok=True)
    work = Path(mkdtemp(prefix="rebuild_",dir=ROOT/".work"))
    print("Clean rebuild directory:",work,flush=True)
    with ZipFile(package) as archive:
        inputs = {name:sha(archive.read(name)) for name in archive.namelist()
                  if name in {"run.py","verify.py","requirements.txt"} or
                  name.startswith(("src/","data/raw/","data/provenance/")) or
                  (name.startswith("method_review/") and name.endswith(".py"))}
        expected = {name:sha(archive.read(name)) for name in archive.namelist()
                    if name.startswith(("data/processed/","results/","method_review/tables/",
                                        "method_review/matched_inputs.png")) and name!=RECORD}
        for name in inputs:
            if inputs[name]!=sha((ROOT/name).read_bytes()):
                raise ValueError(f"Archive and current input disagree: {name}")
            archive.extract(name,work)
    for script in ("run.py","verify.py"):
        subprocess.run([sys.executable,"-X","utf8","-u",script],cwd=work,check=True)
    actual = {f.relative_to(work).as_posix():sha(f.read_bytes())
              for folder in ("data/processed","results","method_review/tables")
              for f in (work/folder).rglob("*") if f.is_file()}
    chart="method_review/matched_inputs.png"
    actual[chart]=sha((work/chart).read_bytes())
    names = sorted(set(actual)|set(expected))
    different = [name for name in names if actual.get(name)!=expected.get(name)]
    report = {"source":"course ZIP, fresh directory, inputs only", "network_needed_for_experiments":False,
              "checked_count":len(names), "byte_identical_count":len(names)-len(different),
              "different_files":different, "checked_paths":names, "input_sha256":inputs,
              "rebuilt_sha256":actual}
    print(f"Reproduced {len(names)-len(different)}/{len(names)} files.",flush=True)
    if different:
        raise RuntimeError("Different files: "+str(different))
    (ROOT/RECORD).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
