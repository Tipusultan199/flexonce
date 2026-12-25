"""The demo page: its JavaScript must give the same numbers as the study code (needs Node.js; skipped where there is none)."""

import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from flexonce import demo


@pytest.fixture(scope="module")
def page(finished, tmp_path_factory):
    out = tmp_path_factory.mktemp("page") / "demo.html"
    about = demo.build(finished / "demo_clip.npz", out, "made-up people")
    return out.read_text(encoding="utf-8"), about


def test_the_page_is_one_file_with_everything_in_it(page):
    text, about = page
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", text).group(1))
    assert about["pieces"] == 5 and len(data["examples"]) == about["examples"] >= 5
    assert not re.search(r'(src|href)="(?!https://github\.com/)', text)  # nothing is loaded from elsewhere
    assert all(0 <= c < sum(e["sign"] == g for e in data["examples"]) for g, c in enumerate(data["chosen"]))


def test_eight_bits_are_enough():
    x = np.random.default_rng(0).normal(0, 40, 4000)
    assert np.abs(demo.unsqueeze(demo.squeeze(x, 400), 400) - x).max() < 4


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_javascript_gives_the_same_numbers(page, tmp_path):
    text = page[0]
    code = re.search(r"<script>(.*)// =+ from here on: the page", text, re.S).group(1)
    script = tmp_path / "page.js"
    script.write_text(code + "\nprepare(); console.log(JSON.stringify({ worst: compareWithPython(), cases: DATA.check.length, right: share(answersFor(wearing(0, false, true))) }));", encoding="utf-8")
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    answer = json.loads(r.stdout)
    assert answer["cases"] >= 15 and answer["worst"] < 1e-3 and 0 <= answer["right"] <= 1
