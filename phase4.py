"""第四阶段盲录与冻结版本对照。作者 杨林。"""
import json
import os
from collections import Counter
from pathlib import Path

from rps_hl.capture import DEFAULT_MANIFEST, DEFAULT_RECORDINGS_ROOT, load_manifest, run_capture
from rps_hl.compare import compare_summaries, format_comparison_markdown
from rps_hl.evaluate import DEFAULT_EVAL_ROOT, evaluate_and_save


def main():
    os.chdir(Path(__file__).resolve().parent)
    specs = load_manifest(DEFAULT_MANIFEST)["场次"]
    paths = []
    print("第四阶段 · 两场录完后统一对比。准备 4 秒，保持 2 秒，收手 1 秒。")
    print("准备好杯子。随手请自然半握。空格开始，校准时清空取景框，R 补拍，Q 退出。")
    for number, scene, tip in [(3, "日常重拍", "按平时坐姿重新落座"),
                               (4, "换光线", "保持距离和背景，调整台灯后再开始")]:
        spec = specs[number - 1]
        if (spec["用途"], spec["场景"]) != ("揭晓", scene):
            raise ValueError("请核对揭晓场次")
        if input(f"【{scene}】{tip}。回车开启预览，Q 退出 > ").strip().lower() == "q":
            return
        folder = run_capture(DEFAULT_MANIFEST, number, DEFAULT_RECORDINGS_ROOT)
        if folder is None:
            return
        meta = json.loads((folder / "session_meta.json").read_text(encoding="utf-8"))
        valid = [t["label"] for t in meta["trials"] if t["valid"]]
        if Counter(valid) != Counter(spec["提示顺序"]) or meta["timings"]["prepare"] != spec["准备秒数"]:
            raise ValueError(f"场次不完整或准备时间不符，请检查 {folder}")
        paths.append(folder)
    print("两场已保存。正在离线对比 A 和 B，请稍候。")
    report = compare_summaries(*[[evaluate_and_save(p, v, DEFAULT_EVAL_ROOT)
                                  for p in paths] for v in ("A", "B")])
    dest = DEFAULT_EVAL_ROOT / paths[-1].name / "AB.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_comparison_markdown(report))
    print("结果已保存", dest)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("已停止。", exc)
    input("按回车关闭窗口。")
