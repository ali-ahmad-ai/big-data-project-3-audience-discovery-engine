"""Run the whole project, step by step.   Usage:  python run_all.py   (about 4 minutes)

The output of each step is also saved as a picture in screenshots/.
"""
import os
import subprocess
import sys
import time

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [("Make the data", ["src/make_data.py"], "1_data"), ("Read the comments", ["src/read_comments.py"], "2_reading"),
         ("Discover patterns", ["src/discover.py"], "3_patterns"), ("Choose next steps", ["src/next_steps.py"], "4_steps"),
         ("Build the web app", ["src/build_app.py"], None),
         ("Run the tests", ["-m", "pytest", "tests", "-v", "--no-header", "-p", "no:cacheprovider", "--color=no", "-rs"], "5_tests"),
         ("Take pictures", ["src/shoot.py"], None), ("Write the report", ["src/make_report.py"], None)]


def picture(text, name):
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), 22)
    lines = [x[:130] for x in text.rstrip().splitlines()]
    img = Image.new("RGB", (int(max(font.getlength(x) for x in lines)) + 56, 30 * len(lines) + 48), "#1e1e1e")
    d = ImageDraw.Draw(img)
    for i, x in enumerate(lines):
        d.text((28, 24 + 30 * i), x, font=font, fill="#7fd1ae" if x.startswith("$ ") else "#efefef")
    img.save(os.path.join(HERE, "screenshots", name + ".png"))


if __name__ == "__main__":
    for d in ("data", "results", "screenshots"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", COLUMNS="100")
    for n, (title, cmd, name) in enumerate(STEPS, 1):
        print(f"\n=== Step {n} of {len(STEPS)}: {title} ===", flush=True)
        t = time.time()
        p = subprocess.run([sys.executable, *cmd], cwd=HERE, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout, flush=True)
        if name:
            shown = "\n".join(x for x in p.stdout.splitlines() if not any("\u0600" <= c <= "\u06ff" for c in x))
            picture("$ python " + ("-m pytest tests -v" if "pytest" in cmd else cmd[0]) + "\n" + shown, name)
        if p.returncode:
            sys.exit(f"Step {n} failed, so the run stopped here.")
        print(f"({time.time() - t:.0f} s)")
