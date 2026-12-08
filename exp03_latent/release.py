"""Build a portable release from an explicit allowlist; do not include participant records."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from common import HERE,PRIOR


def sources(include_results=True):
    root=HERE.parent
    files=list(HERE.glob("*.py"))+list(HERE.glob("*.md"))
    if include_results:
        for folder in ("models","results","figures"):
            files.extend(p for p in (HERE/folder).glob("*") if p.is_file())
    for sub in ("exp01_intrinsic/src/exp01","exp02_hidden_stratification/src/exp02","phase3_positive_heterogeneity/src/p3c"):
        files.extend((root/sub).glob("*.py"))
    for path in ("cohort.py","extension.py","models.py","evaluation.py","train.py","extend.py","render_report.py","PROTOCOL.md",
                 "requirements.txt","results/lock.json","results/frozen_workpoints.csv","reference/static_greedy.json"):
        files.append(PRIOR/path)
    return {p.relative_to(root).as_posix():p for p in files}


def build(pdf,target):
    files=sources()
    files["EXP03-Latent-Research.pdf"]=pdf
    target.parent.mkdir(parents=True,exist_ok=True)
    sums=[]
    with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(files.items()):
            content=path.read_bytes()
            z.writestr(name,content)
            sums.append(sha256(content).hexdigest()+"  "+name)
        z.writestr("SHA256SUMS.txt","\n".join(sums)+"\n")
    with ZipFile(target) as z:
        assert z.testzip() is None
        for row in sums:
            digest,name=row.split("  ",1)
            assert sha256(z.read(name)).hexdigest()==digest
    print(f"{len(files)} checked files, {target.stat().st_size} bytes")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("pdf",type=Path)
    parser.add_argument("zip",type=Path)
    args=parser.parse_args()
    build(args.pdf,args.zip)

