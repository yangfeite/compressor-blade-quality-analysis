"""Package editable Beamer sources and the course deliverables without the local environment."""
import argparse
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
TITLE = "Project Slides -田孜乐、杨非特"
SOURCE = ROOT / "report/overleaf"
OVERLEAF = ROOT / "report/课堂展示_Overleaf.zip"


def archive(path, entries):
    if not all(src.is_file() for src, _ in entries):
        raise FileNotFoundError([str(src) for src, _ in entries if not src.is_file()])
    with ZipFile(path, "w") as z:
        for src, name in sorted(entries, key=lambda entry: str(entry[1])):
            zi = ZipInfo(str(name).replace("\\","/"), date_time=(2026,12,12,0,0,0))
            zi.compress_type = ZIP_DEFLATED
            z.writestr(zi,src.read_bytes())
    with ZipFile(path) as z:
        if len(z.namelist()) != len(entries) or z.testzip() is not None:
            raise ValueError(f"ZIP integrity error: {path}")
    print(path.name, len(entries), "files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overleaf-only", action="store_true")
    args = parser.parse_args()
    tex = (SOURCE / "main.tex").read_text("utf-8")
    figures = sorted(set(re.findall(r"\\plot\{([\w.-]+\.pdf)\}", tex)))
    if not figures:
        raise ValueError("No figure references found in main.tex")
    entries = [(SOURCE/"main.tex","main.tex"),(SOURCE/"README.txt","README.txt")]
    entries.extend((ROOT/"results"/"figures"/name, "figures/"+name) for name in figures)
    archive(OVERLEAF, entries)
    if args.overleaf_only:
        return
    files = [ROOT/x for x in ["README.md","requirements.txt","run.py","verify.py",TITLE+".pdf"]]
    for directory in ["src","docs","data","results","report","method_review"]:
        files.extend(p for p in (ROOT/directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc",".aux",".log",".nav",".toc",".snm",".out"})
    archive(ROOT / (TITLE+".zip"), [(p,p.relative_to(ROOT)) for p in files])


if __name__ == "__main__":
    main()
