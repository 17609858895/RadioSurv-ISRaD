"""Extract only the six analysis inputs from the archived ISRaD release."""
from hashlib import md5
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import shutil

ROOT = Path(__file__).resolve().parent
EXPECTED_MD5 = "3f459aec7f7e29597adfe66b8e1c604c"
def extract(z, member, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with z.open(member) as src, target.open("wb") as out:
        shutil.copyfileobj(src, out)
if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path,help="ISRaD-v2.9.8.zip from Zenodo record 17860507")
    a=p.parse_args()
    with a.archive.open("rb") as f:
        h=md5()
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    if h.hexdigest()!=EXPECTED_MD5: raise SystemExit("Checksum differs from the cited release.")
    with ZipFile(a.archive) as z:
        def member(suffix):
            name,=[n for n in z.namelist() if n.endswith("/"+suffix)]
            return name
        for filename in ["Hua_2021.rda","future14C.rda","mergedatm14C.txt"]:
            extract(z,member(filename),ROOT/"data/_ux"/filename)
        with ZipFile(BytesIO(z.read(member("ISRaD_database_files.zip")))) as db:
            for kind in ["layer","incubation","fraction"]:
                filename=f"ISRaD_extra_flat_{kind}_v 2.9.9.2025-08-14.csv"
                extract(db,filename,ROOT/"compiled_database"/filename)
    print("Verified the official release and extracted three tables and three forcing inputs.")
