"""Typeset the eight-page report from its Markdown, preserving selectable Chinese text."""
import argparse
import base64
from html import escape
from pathlib import Path
import re
from common import HERE
from render_report import CSS,format_section


def section_body(section):
    parts=re.split(r"(^!\[[^\]]*\]\([^\)]+\)$)",section,flags=re.MULTILINE)
    out=[]
    for part in parts:
        if part.startswith("!["):
            m=re.fullmatch(r"!\[(.*?)\]\((.*?)\)",part)
            content=base64.b64encode((HERE/m[2]).read_bytes()).decode("ascii")
            out.append(f'<img alt="{escape(m[1])}" src="data:image/png;base64,{content}">')
        elif part.strip():
            out.append(format_section(part))
    return "\n".join(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--browser",type=str)
    args=parser.parse_args()
    from playwright.sync_api import sync_playwright
    src=(HERE/"REPORT.md").read_text(encoding="utf-8")
    sections=src.split("\n---\n")
    body=[]
    for i,chunk in enumerate(sections,1):
        group="sheet refs" if i==len(sections) else "sheet"
        body.append(f'<section class="{group}"><header><span>心理组 · SCL-90 历史答卷研究</span><span>EXP-03 深化研究</span></header>'
                    f'<main>{section_body(chunk)}</main><footer><span>潜在判定结构学习与动态选题</span><span>{i} / {len(sections)}</span></footer></section>')
    css=CSS+"main p{line-height:1.58} img{max-height:65mm} th,td{line-height:1.37} .sheet:first-child h1{font-size:23pt}"
    html='<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>潜在判定结构学习与动态选题</title><style>'+css+'</style></head><body>'+''.join(body)+'</body></html>'
    cache=HERE/"cache"/"render"
    cache.mkdir(parents=True,exist_ok=True)
    file=cache/"report.html"
    file.write_text(html,encoding="utf-8")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    edge=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    exe=args.browser or (str(edge) if edge.is_file() else None)
    with sync_playwright() as p:
        ctx=p.chromium.launch_persistent_context(str(cache/"browser-profile"),executable_path=exe,headless=True)
        pg=ctx.new_page()
        pg.goto(file.as_uri(),wait_until="load")
        pg.emulate_media(media="print")
        pg.evaluate("() => document.fonts.ready")
        gaps=pg.evaluate("""() => Array.from(document.querySelectorAll('.sheet'),s=>{
          const gap=()=>s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom;
          let size=10.6; while(gap()<12 && size>8.8){size-=0.15;s.style.setProperty('--font',size+'pt')}
          if(gap()<4) throw new Error('Page overflow'); return Math.round(gap());
        })""")
        pg.pdf(path=str(args.output.resolve()),print_background=True,prefer_css_page_size=True,tagged=True)
        ctx.close()
    print("Page footer clearances:",gaps)


if __name__=="__main__":
    main()

