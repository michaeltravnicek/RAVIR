# Large files (weights and probabilities) of finished experiments are on the disk D, this moves them there and back. The list with their
# sizes and SHA-256 is predani/presunute_vahy.csv, the paths in it are relative to the project. Tables, pictures and diaries stay in the project.
#   python predani/vahy.py list                                  what is on the disk D, by folder
#   python predani/vahy.py back morph_preencoder/results/final4  copies a folder or a file back (it stays on D too)
#   python predani/vahy.py check                                 reads everything on D again and compares it with the list
#   python predani/vahy.py move FOLDER_OR_FILE ...               copies there, compares, and only then deletes here
# The disk D is /dev/sda2 (NTFS). After a restart of the computer it has to be mounted:  udisksctl mount -b /dev/sda2
import csv
import hashlib
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISK = Path(os.environ.get("RAVIR_VAHY", "/media/michael/C20EE1380EE1265F/RAVIR_vahy"))
LIST, KINDS = ROOT / "predani/presunute_vahy.csv", {".pt", ".npz", ".h5", ".pth"}


def sha(path: Path, from_disk: bool = False) -> str:
    out = hashlib.sha256()
    with open(path, "rb") as f:
        if from_disk:  # not from the memory where the system still has the copy
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while block := f.read(1 << 22):
            out.update(block)
    return out.hexdigest()


def read() -> dict[str, tuple[int, str]]:
    return {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(open(LIST))} if LIST.exists() else {}


def write(rows: dict[str, tuple[int, str]]) -> None:
    new = LIST.with_suffix(".new")
    with open(new, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("path", "bytes", "sha256"))
        w.writerows((p, *rows[p]) for p in sorted(rows))
    new.replace(LIST)


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as a, open(target, "wb") as b:
        shutil.copyfileobj(a, b, 1 << 22)
        b.flush()
        os.fsync(b.fileno())


def main() -> None:
    what, names, rows, bad = sys.argv[1], sys.argv[2:], read(), 0
    if not DISK.is_dir() and what != "list":
        raise SystemExit(f"{DISK} is not there, mount the disk: udisksctl mount -b /dev/sda2")
    if what == "list":
        folders = defaultdict(lambda: [0, 0])
        for p, (size, _) in rows.items():
            folders[str(Path(p).parent)][0] += size
            folders[str(Path(p).parent)][1] += 1
        for f, (size, n) in sorted(folders.items()):
            print(f"{size / 1e6:8.0f} MB {n:4} files  {f}")
        print(f"{sum(s for s, _ in rows.values()) / 1e9:.1f} GB together")
    elif what == "check":
        for p, (_, h) in rows.items():
            if not (DISK / p).exists() or sha(DISK / p, True) != h:
                bad += 1
                print("BAD", p)
        print(len(rows), "files, bad", bad)
    elif what == "back":
        for p in [p for p in rows if any(p == n.rstrip("/") or p.startswith(n.rstrip("/") + "/") for n in names)]:
            copy(DISK / p, ROOT / p)
            print("back" if sha(ROOT / p) == rows[p][1] else "BAD", p)
    elif what == "register":  # files which were moved before this script existed
        for f in sorted(DISK.rglob("*")):
            p = str(f.relative_to(DISK))
            if f.suffix in KINDS and p not in rows:
                rows[p] = (f.stat().st_size, sha(f))
        write(rows)
        print(len(rows), "files in the list")
    elif what == "move":
        total = 0
        for n in names:
            for f in sorted([Path(n)] if Path(n).is_file() else Path(n).rglob("*")):
                if not f.is_file() or f.is_symlink() or f.suffix not in KINDS:
                    continue
                p = str(f.resolve().relative_to(ROOT))
                h, target = sha(f), DISK / p
                if not target.exists():
                    copy(f, target)
                if sha(target, True) != h:
                    bad += 1
                    print("BAD, stays here:", p, flush=True)
                    continue
                rows[p] = (f.stat().st_size, h)
                write(rows)  # the list first, only then the deletion
                f.unlink()
                total += rows[p][0]
            print(f"done {n}, {total / 1e9:.1f} GB so far", flush=True)
        print("bad", bad)
    else:
        raise SystemExit(f"unknown: {what}")


if __name__ == "__main__":
    main()
