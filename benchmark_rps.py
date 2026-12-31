"""同录像、同评分、独立进程对照。作者 杨林。"""
from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from rps_hl.video_io import load_session, validate_session_integrity
from rps_hl.recognizers import get_recognizer
from rps_hl.recognizers.tiny_cnn import WEIGHTS
from rps_hl.evaluate import score_session
from rps_hl.types import FrameDecision

OUT = Path("eval_outputs/three_way")
VERSIONS = ("B", "CNN", "MP_S")


def peak_mib():
    if os.name != "nt":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [("size",ctypes.c_uint32), ("faults",ctypes.c_uint32),
                    ("peak",ctypes.c_size_t), ("rest",ctypes.c_size_t*7)]
    data = Memory()
    data.size = ctypes.sizeof(data)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(data),data.size)
    return round(data.peak/2**20,1) if ok else None


def benchmark(version):
    cv2.setNumThreads(1)
    model = get_recognizer(version)
    summaries, times = [], []
    cpu = 0.
    for i in (3,4):
        folder, = Path("recordings").glob(f"s{i}_揭晓_*")
        session = load_session(folder)
        if session.meta["purpose"] != "揭晓":
            raise ValueError(folder)
        lo,hi = session.get_calibration_slice()
        cap = cv2.VideoCapture(str(session.video_path))
        decisions, calib = [], []
        start = len(times)
        dest = OUT / folder.name / version
        dest.mkdir(parents=True,exist_ok=True)
        try:
            for idx,t in enumerate(session.timestamps):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"解码中断 {folder} {idx}")
                if idx < hi:
                    if idx >= lo:
                        calib.append(frame)
                    decisions.append(FrameDecision(None, False, False, "校准"))
                    if idx+1 == hi:
                        model.reset(calib, session.timestamps[lo:hi].tolist())
                        calib.clear()
                    continue
                c = time.process_time()
                t0 = time.perf_counter()
                d = model.step(frame,float(t))
                times.append(time.perf_counter()-t0)
                cpu += time.process_time()-c
                d.debug_mask = None
                d.debug_overlay = {}
                decisions.append(d)
            if cap.read()[0]:
                raise ValueError("录像多出帧")
        finally:
            cap.release()
        validate_session_integrity(session,len(decisions))
        summary = score_session(session,model,decisions,sum(times[start:]))
        summaries.append(summary)
        with (dest/"frames.jsonl").open("w",encoding="utf8") as f:
            for j,d in enumerate(decisions):
                print(json.dumps(d.to_log_dict(j,float(session.timestamps[j])),ensure_ascii=False),file=f)
        print(version,folder.name,summary["metrics"],flush=True)
    files = dict(CNN=WEIGHTS, MP_S=Path("models/gesture_recognizer.task"))
    result = dict(author="杨林", version=version, sessions=summaries,
                  frames=len(times), fps=round(len(times)/sum(times),1),
                  median_ms=round(float(np.median(times))*1000,3),
                  p95_ms=round(float(np.percentile(times,95))*1000,3),
                  cpu_s=round(cpu,2),peak_process_mib=peak_mib(),
                  weight_bytes=files[version].stat().st_size if version in files else 0)
    (OUT/f"{version}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")


if __name__ == "__main__":
    if len(sys.argv)>1:
        benchmark(sys.argv[1])
    else:
        for version in VERSIONS:
            subprocess.run([sys.executable,"-X","utf8",__file__,version],check=True)
