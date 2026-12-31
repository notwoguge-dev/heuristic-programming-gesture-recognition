"""准备冻结评测依赖。作者 杨林。只写缺失且校验通过的模型。"""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
       "gesture_recognizer/float16/1/gesture_recognizer.task")


def main():
    frozen = json.loads((ROOT / "挑战盲测冻结.json").read_text(encoding="utf8"))
    for name in ("models/tiny_rps.pt", "models/gesture_recognizer.task"):
        dest = ROOT / name
        if dest.exists():
            data = dest.read_bytes()
        elif name.endswith(".pt"):
            data = (ROOT / "snapshot" / name).read_bytes()
        else:
            with urlopen(URL, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != frozen["sha256"][name]:
            raise ValueError(f"{name} 与冻结版本不符，未覆盖原文件。")
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            with dest.open("xb") as fp:
                fp.write(data)
        print("通过", name)


if __name__ == "__main__":
    main()
