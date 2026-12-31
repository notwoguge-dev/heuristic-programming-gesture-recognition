"""独立盲测。录完所有场次后才评分。作者 杨林。"""
from pathlib import Path
import hashlib
import json
import os
import sys
from collections import Counter

from rps_hl.capture import run_capture, load_manifest
from rps_hl.evaluate import evaluate_and_save
from rps_hl.video_io import load_session, validate_session_integrity

MANIFEST = Path("融合盲测清单.json")
LOCK = Path("融合盲测冻结.json")
ROOT = Path("recordings/fusion_blind")
OUT = Path("eval_outputs/fusion_blind")
VERSIONS = ("FUSION", "MP_S", "B", "CNN")


def check_lock():
    spec = load_manifest(LOCK)
    for name, expected in spec["sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"冻结后文件发生变化 {name}")


def validate(folder, spec):
    s = load_session(folder)
    m = s.meta
    if (m["purpose"],m["scene"]) != ("融合盲测",spec["场景"]):
        raise ValueError("场次不匹配")
    labels = [t["label"] for t in m["trials"] if t["valid"]]
    if Counter(labels) != Counter(spec["提示顺序"]):
        raise ValueError("有效片段不完整")
    validate_session_integrity(s,len(s.read_all_frames()))


def score(paths):
    check_lock()
    specs = load_manifest(MANIFEST)["场次"]
    if len(paths) != len(specs):
        raise ValueError("需要全部场次")
    for folder, spec in zip(paths, specs):
        validate(folder,spec)
    out = OUT / paths[0].name
    lines = ["# 全新盲测结果", "", "杨林", "",
             "| 版本 | 正例认对 | 负例误触发 | 综合通过 | 准备触发 | 收手触发 |",
             "|---|---:|---:|---:|---:|---:|"]
    passed = {}
    for version in VERSIONS:
        print(f"正在回放 {version}，请稍候……", flush=True)
        runs = [evaluate_and_save(folder, version, out) for folder in paths]
        trials = [t for run in runs for t in run["trials"]]
        pos = [t for t in trials if t["is_target"]]
        neg = [t for t in trials if not t["is_target"]]
        tp = sum(t["passed"] for t in pos)
        fp = sum(not t["passed"] for t in neg)
        passed[version] = sum(t["passed"] for t in trials)
        prep = sum(t["prep_false_trigger"] for t in trials)
        end = sum(t["retract_false_trigger"] for t in trials)
        lines.append(f"| {version} | {tp}/{len(pos)} | {fp}/{len(neg)} | "
                     f"{passed[version]}/{len(trials)} | {prep} | {end} |")
    check_lock()
    diff = passed["FUSION"] - passed["MP_S"]
    result = "持平" if not diff else ("领先" if diff>0 else "落后") + f" {abs(diff)} 段"
    lines.extend(["",f"按本次综合通过数，融合版相对 MediaPipe {result}。仅限本次录像。"])
    report = "\n".join(lines)
    (out/"结果.md").write_text(report,encoding="utf8")
    print(report, "\n结果保存在", out.resolve())


def main():
    os.chdir(Path(__file__).resolve().parent)
    check_lock()
    paths = [Path(x) for x in sys.argv[1:]]
    specs = load_manifest(MANIFEST)["场次"]
    print("融合盲测 · 请备好杯子。准备 4 秒，保持 2 秒，收手 1 秒。")
    print("随手自然半握，拿杯时杯子入框。空格开始，先清空取景框。R 补拍，Q 退出。")
    for i,tip in enumerate(("日常坐姿和光照","保持距离，换一下光线再开始")):
        if i < len(paths):
            validate(paths[i],specs[i])
            continue
        if input(f"【{specs[i]['场景']}】{tip}。按回车开启预览，Q 退出 > ").strip().lower()=="q":
            return
        folder = run_capture(MANIFEST,i+1,ROOT)
        if folder is None:
            return
        print("正在核对文件",folder)
        validate(folder,specs[i])
        paths.append(folder)
    print("两段都已保存，正在统一评分。")
    score(paths)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("已停止。", exc)
    input("按回车关闭窗口。")
