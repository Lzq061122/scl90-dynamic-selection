"""Print the Chinese research report from its Markdown source and aggregate figures."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
import base64
import re
import shutil
import tempfile


HERE = Path(__file__).resolve().parent


def inline(value):
    value = escape(value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)", r'<a href="\2">\1</a>', value)


def format_section(source):
    output = []
    lines = iter(source.strip().splitlines())
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("|"):
            rows = []
            while line.startswith("|"):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    tag = "th" if not rows else "td"
                    rows.append("<tr>" + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in cells) + "</tr>")
                line = next(lines, "").strip()
            output.append("<table>" + "".join(rows) + "</table>")
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            content = base64.b64encode((HERE / match[2]).read_bytes()).decode("ascii")
            output.append(f'<img alt="{escape(match[1])}" src="data:image/png;base64,{content}">')
        elif line.startswith("## "):
            output.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("# "):
            title = line[2:].removeprefix("EXP-03 ")
            output.append(f"<h1>{inline(title)}</h1>")
        else:
            group = "caption" if re.match(r"图 \d+", line) else "text"
            if line.startswith("SCL-90 历史"):
                group = "subtitle"
            output.append(f'<p class="{group}">{inline(line)}</p>')
    return "\n".join(output)


CSS = """
@page { size: A4; margin: 0; }
* { box-sizing:border-box; }
html,body { margin:0; padding:0; }
body { color:#233841; font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;
       -webkit-print-color-adjust:exact; print-color-adjust:exact; }
.sheet { width:210mm; height:297mm; padding:12mm 17mm 15mm; position:relative;
         overflow:hidden; break-after:page; background:white; --font:10.6pt; }
.sheet:last-child { break-after:auto; }
header,footer { display:flex; justify-content:space-between; align-items:center;
         font-size:8pt; letter-spacing:.06em; color:#506c72; }
header { border-bottom:.6mm solid #16756f; padding-bottom:2.4mm; margin-bottom:6mm; }
footer { position:absolute; bottom:8mm; left:17mm; right:17mm;
         padding-top:2mm; border-top:.22mm solid #cbd9d9; }
h1,h2 { color:#102f3b; line-height:1.24; }
h1 { font-size:24pt; margin:0 0 2mm; letter-spacing:.015em; }
h2 { font-size:20pt; margin:0 0 5mm; }
.sheet:first-child h2 { font-size:15pt; margin:5.4mm 0 2.4mm; }
p { font-size:var(--font); line-height:1.65; margin:0 0 2.9mm;
    overflow-wrap:anywhere; text-align:justify; }
strong { color:#0c5452; font-weight:700; }
.subtitle { font-size:9.6pt; color:#486770; }
table { width:100%; border-collapse:collapse; margin:3.5mm 0; line-height:1.45; }
th,td { border-bottom:.2mm solid #d2dfdf; padding:1.55mm 1.7mm; text-align:left;
        font-size:calc(var(--font) * .83); overflow-wrap:anywhere; vertical-align:middle; }
th { color:#fff; background:#195752; font-weight:600; }
th strong { color:#fff; }
tr:nth-child(odd) td { background:#f1f7f6; }
td:first-child { color:#213e46; }
img { display:block; max-height:62mm; max-width:100%; width:auto; margin:2mm auto .7mm; }
.caption { font-size:8.5pt; color:#4a626b; line-height:1.43; margin:0 0 3mm; }
a { color:#166e71; text-decoration:underline; }
code { color:#225753; }
.refs p { line-height:1.49; font-size:calc(var(--font) * .92); margin-bottom:2.7mm; }
.refs th,.refs td { padding:1.35mm 1.7mm; }
"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--browser", help="Optional local Chromium/Edge/Chrome executable")
    args = parser.parse_args()
    from playwright.sync_api import sync_playwright
    sections = (HERE / "REPORT.md").read_text(encoding="utf-8").split("\n---\n")
    pages = []
    for number, section in enumerate(sections, 1):
        page_class = "sheet refs" if number == len(sections) else "sheet"
        pages.append(f'<section class="{page_class}"><header><span>心理组 · SCL-90 研究</span>'
                     f'<span>EXP-03</span></header><main>{format_section(section)}</main>'
                     f'<footer><span>判定边界感知的风险学习与序贯决策</span>'
                     f'<span>{number} / {len(sections)}</span></footer></section>')
    html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>EXP-03 研究报告</title>'
    html += '<style>' + CSS + '</style><body>' + "".join(pages) + '</body></html>'
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    executable = args.browser or (str(edge) if edge.exists() else shutil.which("chromium"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as engine:
        target = Path(tmp) / "report.html"
        target.write_text(html, encoding="utf-8")
        browser = engine.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page()
        page.goto(target.as_uri(), wait_until="load")
        page.emulate_media(media="print")
        layout = page.evaluate("""() => {
          const list = [];
          for (const sheet of document.querySelectorAll('.sheet')) {
            const main = sheet.querySelector('main'), footer = sheet.querySelector('footer');
            const gap = () => footer.getBoundingClientRect().top - main.getBoundingClientRect().bottom;
            let size = 10.6;
            while (gap() < 6 && size > 8.8) {
              size -= 0.15; sheet.style.setProperty('--font', size + 'pt');
            }
            if (gap() < 4) throw new Error('Body overlaps footer on page ' + (list.length + 1));
            list.push({page:list.length + 1, font_pt:size, footer_clearance_px:Math.round(gap())});
          }
          return list;
        }""")
        page.pdf(path=str(args.output.resolve()), prefer_css_page_size=True, print_background=True,
                 display_header_footer=False, tagged=True)
        browser.close()
    print(layout)


if __name__ == "__main__":
    main()
