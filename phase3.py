"""第三阶段开发集采集与初版复测。作者 杨林。"""
import json
import os
from pathlib import Path
from collections import Counter
from rps_hl.capture import run_capture, DEFAULT_MANIFEST, DEFAULT_RECORDINGS_ROOT
from rps_hl.evaluate import evaluate_and_save, format_summary_text, DEFAULT_EVAL_ROOT


def main():
    os.chdir(Path(__file__).resolve().parent)
    manifest = Path(DEFAULT_MANIFEST)
    specs = json.loads(manifest.read_text(encoding="utf-8"))["场次"]
    reports = []
    print("第三阶段 · 开发集。请备好杯子。只录框内画面，不录音。")
    print("空格开始，校准时保持空框。做错按 R 补拍，Q 退出。")
    for i, scene in enumerate(("日常", "换距离")):
        spec = specs[i]
        if (spec["用途"], spec["场景"]) != ("开发", scene):
            raise ValueError("开发场次与计划不一致，已停止。")
        tip = "正常坐姿" if not i else "保持光线和背景不变，手离镜头更远，仍完整入框"
        if input(f"【{scene}】{tip}。回车开启预览，Q 退出 > ").strip().lower() == "q":
            return
        path = run_capture(manifest, i + 1, DEFAULT_RECORDINGS_ROOT)
        if path is None:
            return
        print(f"录像已保存到 {path}")
        meta = json.loads((path / "session_meta.json").read_text(encoding="utf-8"))
        labels = [t["label"] for t in meta["trials"] if t["valid"]]
        if meta["purpose"] != "开发" or meta["scene"] != scene or Counter(labels) != Counter(spec["提示顺序"]):
            raise ValueError("采集内容与开发清单不符，停止评分。")
        reports.append(path)
    print("两场均已录完，正在离线评分。")
    for path in reports:
        print(format_summary_text(evaluate_and_save(path, "A", DEFAULT_EVAL_ROOT)))
    print("评分已保存到", DEFAULT_EVAL_ROOT.resolve())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("已停止。", exc)
    input("按回车关闭窗口。")
