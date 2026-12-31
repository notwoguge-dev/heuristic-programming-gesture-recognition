"""对已归档的记录和图片做本地核验。作者 杨林。"""
from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import io
import zipfile
import json
import subprocess
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "01_原作" / "beating-neural-nets"
AUX = ROOT / "03_数据与工具"
CAT = ROOT / "来源清单.csv"


def check_sources():
    with CAT.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        p = ROOT / r["本地路径"]
        if p.is_dir():
            def git(*args):
                return subprocess.check_output(["git", "-C", str(p), *args], text=True).strip()
            if git("status", "--porcelain", "--untracked-files=no"):
                raise ValueError(f"仓库中有已跟踪文件发生变化 {p}")
            identity = git("rev-parse", "HEAD")
        else:
            identity = hashlib.sha256(p.read_bytes()).hexdigest()
            if p.suffix == ".pdf":
                with pymupdf.open(p) as pdf:
                    if not pdf.page_count or not pdf[0].get_text().strip():
                        raise ValueError(p)
                    for page in pdf:
                        page.get_pixmap(matrix=pymupdf.Matrix(0.2, 0.2))
            if p.suffix == ".ipynb":
                if not json.loads(p.read_bytes())["cells"]:
                    raise ValueError(p)
        if identity != r["校验值"]:
            raise ValueError(p)
    print("归档来源核对通过", len(rows), "项。论文 PDF", len(list((ROOT/"02_论文").glob("*.pdf"))), "篇。")


def check_predictions():
    paths = sorted((SRC/"imagenet").glob("*/evaluation/*.csv.gz"))
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len({r["filename"] for r in rows}) != len(rows):
            raise ValueError("有重复文件名")
        n = len(rows)
        top1 = sum(r["true_class"] == r["pred1"] for r in rows)
        top5 = sum(r["true_class"] in [r[f"pred{i}"] for i in range(1, 6)] for r in rows)
        print(path.relative_to(SRC).as_posix(), f"Top-1 {top1}/{n} = {top1/n:.3%}，Top-5 {top5}/{n} = {top5/n:.3%}")


def check_sample():
    labels = Counter()
    digests = set()
    with zipfile.ZipFile(AUX / "MediaPipe_RPS样例.zip") as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            data = z.read(entry)
            with Image.open(io.BytesIO(data)) as im:
                im.load()
            labels[Path(entry.filename).parent.name] += 1
            digests.add(hashlib.sha256(data).hexdigest())
    print("样例解码", sum(labels.values()), "张，按文件 SHA-256 去重", len(digests), "张。", dict(sorted(labels.items())))


if __name__ == "__main__":
    print("整理与复核　杨林｜只核对已发布的记录和样例，不运行上游代码。")
    check_sources()
    check_predictions()
    check_sample()
