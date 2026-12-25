"""web/index.html に three.js を埋め込み、ネットなしでも開ける1個の HTML にする。

    python web/bundle.py            # dist/snow-field-web.html を作る
"""

import base64
import re
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
page = (root / "web/index.html").read_text(encoding="utf-8")
url = re.search(r'"three":"(https://[^"]+)"', page).group(1)
with urllib.request.urlopen(url, timeout=30) as reply:
    code = base64.b64encode(reply.read()).decode()
out = root / "dist/snow-field-web.html"
out.parent.mkdir(exist_ok=True)
out.write_text(page.replace(url, "data:text/javascript;base64," + code), encoding="utf-8")
print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
