"""Builds the web edition of the book into docs/, ready to be served by GitHub Pages:

  docs/index.html        the home page: the cover, a network that trains as you watch, and the contents
  docs/book/*.html       one page for each chapter and each front- and back-matter section
  docs/playground.html   the live network (its markup is in playground.src.html)
  docs/web/img/          the figures, copied from assets/ and docs/course/figures/

The pages are made from course.src.html, the same source as the PDF. The stylesheet and scripts in docs/web/
(site.css, site.js, network.js, playground.js) are written by hand; this script only links to them.

Needs only Python 3.  Usage, from the project folder:  python docs/course/build_web.py
"""
import html as htmllib
import re
import shutil
from pathlib import Path

from booksource import INDEX_SLOT, expand, index_html, number_index_markers, read, see_references

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
REPO_ROOT = DOCS.parent
BOOK_DIR = DOCS / "book"
IMG_DIR = DOCS / "web" / "img"
PLAYGROUND_SRC = HERE / "playground.src.html"

TITLE = "Neural Networks from Scratch"
AUTHOR = "Brian Lukonsolo"
REPO = "https://github.com/brianlukonsolo/SingleLayerNeuralNetwork"
PDF = "neural-network-course.pdf"
DESCRIPTION = ("A hands-on course in plain algebra: learn exactly how a small neural network learns, one "
               "multiplication at a time, and watch it train in your browser.")


# ------------------------------------------------------------------ reading the source

_, body = read()
body, index_terms = number_index_markers(expand(body))
see_refs = see_references(body)
sections = [dict(re.findall(r'(\w[\w-]*)="([^"]*)"', attrs), html=inner)
            for attrs, inner in re.findall(r'<section ((?:[^>"]|"[^"]*")+)>(.*?)</section>', body, re.S)]
by_id = {s["id"]: s for s in sections}

# The pages of the web book, in reading order. The cover, title page, copyright page, contents and part pages
# become the home page instead.
PAGES = [s for s in sections if s["data-kind"] in ("front", "chapter", "back") and s["id"] != "contents"]
FILE = {s["id"]: ("terms" if s["id"] == "index" else s["id"]) + ".html" for s in PAGES}
ORDER = {s["id"]: i for i, s in enumerate(PAGES)}
HOME_ANCHORS = {"cover": "", "title": "", "copyright": "#about", "contents": "#contents",
                "part1": "#part1", "part2": "#part2", "part3": "#part3", "part4": "#part4"}

# which page every element id lives on, so a link to #ix12 or #ch4 can point at the right file
ANCHOR_PAGE = {}
for s in PAGES:
    for anchor in re.findall(r'\bid="([^"]+)"', s["html"]):
        ANCHOR_PAGE[anchor] = s["id"]


def text_of(fragment):
    return htmllib.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def first(pattern, fragment):
    return re.search(pattern, fragment, re.S).group(1)


def page_title(s):
    if s["data-kind"] == "chapter":
        return f"Chapter {s['id'][2:]}: {text_of(first(r'<h2>(.*?)</h2>', s['html']))}"
    return s["data-head"].replace(" · ", ": ")


def short_label(s):
    """How an index entry names a page: Ch. 4, App. B, Intro, Answers."""
    if s["data-kind"] == "chapter":
        return f"Ch.&nbsp;{s['id'][2:]}"
    if s["id"].startswith("app"):
        return f"App.&nbsp;{s['id'][3:]}"
    return {"howto": "Intro", "answers": "Answers", "index": "Index"}[s["id"]]


# the contents, as rows of (classes, target, number, title, description)
TOC = []
for cls, target, inner in re.findall(r'<a(?: class="([^"]*)")? href="#([^"]+)">(.*?)</a>',
                                     first(r'<nav class="toc">(.*?)</nav>', by_id["contents"]["html"]), re.S):
    span = lambda name: text_of(first(rf'<span class="{name}">(.*?)</span>', inner)) if f'class="{name}"' in inner else ""
    TOC.append((cls.split(), target, span("num"), span("t"), span("d")))


# ------------------------------------------------------------------ turning a section into a web page

def resolve(target, here, in_book):
    """Where a link to #target goes, from the page `here` (a section id, or None for the home and playground pages)."""
    to_book, to_root = ("", "../") if in_book else ("book/", "")
    if target in FILE:
        return to_book + FILE[target]
    if target in ANCHOR_PAGE:
        page = ANCHOR_PAGE[target]
        return f"#{target}" if page == here else f"{to_book}{FILE[page]}#{target}"
    return f"{to_root}index.html{HOME_ANCHORS[target]}"


def relink(fragment, here, in_book):
    return re.sub(r'href="#([^"]+)"', lambda m: f'href="{resolve(m.group(1), here, in_book)}"', fragment)


def place_images(fragment, root):
    """Copies every image into docs/web/img and points the page at the copy. Sizes come from the stylesheet."""
    def move(m):
        src = m.group(1)
        origin = REPO_ROOT / src[len("../../"):] if src.startswith("../../") else HERE / src
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, IMG_DIR / origin.name)
        return f'src="{root}web/img/{origin.name}" loading="lazy" decoding="async"'
    fragment = re.sub(r'src="([^"]+)"', move, fragment)
    return re.sub(r'(<img [^>]*?) style="width:[^"]*"', r"\1", fragment)


def live(title, html):
    return f'\n  <aside class="live"><div class="box-title">{title}</div>{html}</aside>\n'


SIGMOID_CALCULATOR = '''
  <aside class="live" data-sigmoid hidden>
    <div class="box-title">Work it out here</div>
    <p><label for="sigmoid-z">Type any total <i>z</i></label> <input id="sigmoid-z" type="number" step="any" value="0.3775" inputmode="decimal"></p>
    <table class="calc"><thead><tr><th>Step</th><th>Calculation</th><th class="num">Result</th></tr></thead><tbody data-rows></tbody></table>
  </aside>
'''

# Things only the web edition has: a sigmoid calculator, and links into the live network where a chapter's
# numbers can be watched changing. Each is placed straight after a unique piece of the chapter's text.
WEB_EXTRAS = [
    ("ch3", "<code>=1/(1+EXP(-0.3775))</code>.</p>", SIGMOID_CALCULATOR),
    ("ch4", "[0.593270, 0.596884]</pre></div>", live("See it live", (
        '<p>The <a href="../playground.html">live network</a> runs this forward pass in your browser. Change the '
        'inputs and every total and output updates; its worked-out panel shows the same calculations as this chapter.</p>'))),
    ("ch9", "That's one epoch of learning, done by hand.</p></div>", live("See it live", (
        '<p>Open the <a href="../playground.html?rate=0.5">live network at learning rate 0.5</a>. At epoch 0, its '
        'worked-out panel shows every number in this chapter; press <b>Forward one</b> to apply them.</p>'))),
    ("ch10", "This is called <b>saturation</b>.</p>", live("Try the learning rates live", (
        '<ul><li><a href="../playground.html?rate=0.5">Rate 0.5</a>: 5,500 epochs</li>'
        '<li><a href="../playground.html">Rate 40.5</a>: 66 epochs</li>'
        '<li><a href="../playground.html?rate=100&amp;t1=0.3&amp;t2=0.6">Rate 100, targets 0.3 and 0.6</a>: zig-zags for 168 epochs</li>'
        '<li><a href="../playground.html?rate=1000&amp;t1=0.3&amp;t2=0.6">Rate 1000, targets 0.3 and 0.6</a>: saturated, stuck for 10,000 epochs</li></ul>'))),
    ("ch12", "Where does it start to zig-zag, and where does it get stuck?</p>", live("Try it live", (
        '<p>The <a href="../playground.html?t1=0.3&amp;t2=0.6">live network with targets 0.3 and 0.6</a> makes '
        'this quick: type each learning rate and read off the number of epochs.</p>'))),
]


def web_index_links(ids):
    """One link per page an index term appears on, in reading order, named by chapter."""
    pages = {}
    for n in ids:
        pages.setdefault(ANCHOR_PAGE[f"ix{n}"], n)
    return ", ".join(f'<a href="{FILE[page]}#ix{n}">{short_label(by_id[page])}</a>'
                     for page, n in sorted(pages.items(), key=lambda item: ORDER[item[0]]))


def chapter_html(s):
    html = s["html"]
    for sid, anchor, extra in WEB_EXTRAS:
        if sid == s["id"]:
            assert html.count(anchor) == 1, (sid, anchor)
            html = html.replace(anchor, anchor + extra)
    html = html.replace(INDEX_SLOT, index_html(index_terms, see_refs, web_index_links))
    html = re.sub(r"<table\b", '<div class="tw"><table', html).replace("</table>", "</table></div>")
    html = place_images(relink(html, s["id"], True), "../")
    kind = s["data-kind"]
    return f'<article class="page {kind} {s.get("class", "")}" id="top" data-page="{s["id"]}">{html}</article>'


# ------------------------------------------------------------------ the page around the content

COPYRIGHT = text_of(first(r"<p>(Copyright ©.*?)</p>", by_id["copyright"]["html"]))


def sidebar(here, in_book):
    to_book, to_root = ("", "../") if in_book else ("book/", "")
    rows = []
    for cls, target, num, title, _ in TOC:
        if "part" in cls and "bm" not in cls:
            rows.append(f'<div class="grp"><span class="pnum">{num}</span> {title}</div>')
            continue
        current = ' aria-current="page"' if target == here else ""
        number = f'<span class="num">{num}</span>' if num else ""
        kind = " bm" if ("bm" in cls or "fm" in cls) else ""
        rows.append(f'<a class="row{kind}" href="{to_book}{FILE[target]}"{current}>{number}<span class="t">{title}</span></a>')
    live_current = ' aria-current="page"' if here == "playground" else ""
    return (f'<nav class="sidebar" id="sidebar" aria-label="Contents">\n'
            f'<a class="sidebar-home" href="{to_root}index.html">{TITLE}</a>\n'
            f'<a class="row live-link" href="{to_root}playground.html"{live_current}><span class="t">The live network</span></a>\n'
            + "\n".join(rows) + "\n</nav>")


def pager(i):
    previous = PAGES[i - 1] if i > 0 else None
    following = PAGES[i + 1] if i + 1 < len(PAGES) else None
    left = (f'<a class="prev" href="{FILE[previous["id"]]}"><span class="dir">Previous</span>{page_title(previous)}</a>'
            if previous else '<a class="prev" href="../index.html"><span class="dir">Previous</span>Home</a>')
    right = (f'<a class="next" href="{FILE[following["id"]]}"><span class="dir">Next</span>{page_title(following)}</a>'
             if following else '<a class="next" href="../playground.html"><span class="dir">Next</span>The live network</a>')
    return f'<nav class="pager" aria-label="Previous and next">{left}{right}</nav>'


def write_page(path, title, main, here=None, in_book=False, scripts=(), body_class="", with_sidebar=True,
               description=DESCRIPTION):
    root = "../" if in_book else ""
    menu = ('<button class="bar-menu" type="button" aria-controls="sidebar" aria-expanded="false">Contents</button>'
            if with_sidebar else "")
    frame_class = "frame" + (" has-side" if with_sidebar else "")
    side = sidebar(here, in_book) + '\n<div class="scrim" hidden></div>' if with_sidebar else ""
    tags = "\n".join(f'<script src="{root}web/{name}" defer></script>' for name in ("site.js",) + tuple(scripts))
    page = f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{htmllib.escape(title)}</title>
<meta name="description" content="{htmllib.escape(description)}">
<meta name="author" content="{AUTHOR}">
<meta name="color-scheme" content="light dark">
<meta property="og:title" content="{htmllib.escape(title)}">
<meta property="og:description" content="{htmllib.escape(description)}">
<link rel="icon" href="{root}web/img/logo.svg" type="image/svg+xml">
<link rel="stylesheet" href="{root}web/site.css">
<script>try{{var t=localStorage.getItem("theme")}}catch(e){{}}document.documentElement.dataset.theme=t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light");</script>
{tags}
</head>
<body class="{body_class}">
<a class="skip" href="#main">Skip to the text</a>
<header class="bar">
  {menu}
  <a class="bar-title" href="{root}index.html">{TITLE}</a>
  <nav class="bar-links" aria-label="Site">
    <a href="{root}playground.html"{' aria-current="page"' if here == "playground" else ""}>Live network</a>
    <a href="{root}{PDF}">PDF</a>
    <button class="bar-theme" type="button">Dark mode</button>
  </nav>
</header>
<div class="{frame_class}">
{side}
<main id="main">
{main}
<footer class="foot">
  <p>{TITLE}, created by {AUTHOR}. {COPYRIGHT}</p>
  <p><a href="{root}{PDF}">Download the PDF</a> <a href="{REPO}">Source code on GitHub</a></p>
</footer>
</main>
</div>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


# ------------------------------------------------------------------ the home page

def home_main():
    cover = by_id["cover"]["html"]
    kicker = text_of(first(r'<div class="kicker">(.*?)</div>', cover))
    heading = first(r"<h1>(.*?)</h1>", cover)
    sub = first(r'<div class="sub">(.*?)</div>', cover)
    version = text_of(first(r'<div class="tp-foot">.*?<br>(.*?)</span>', by_id["title"]["html"]))
    place_images('<img src="figures/cover-art.svg">', "")
    hero = f"""<section class="hero">
  <div class="hero-grid" aria-hidden="true"></div>
  <div class="hero-text">
    <p class="kicker">{kicker}</p>
    <h1>{heading}</h1>
    <p class="hero-sub">{sub}</p>
    <p class="hero-actions"><a class="btn btn-light" href="book/howto.html">Start reading</a>
      <a class="btn btn-line" href="playground.html">Open the live network</a></p>
    <p class="hero-meta">Created by {AUTHOR}. First edition. Also available as a <a href="{PDF}">PDF e-book</a>.</p>
  </div>
  <figure class="hero-net">
    <img class="hero-fallback" src="web/img/cover-art.svg" alt="The 2-2-2 network with its starting weights">
    <svg id="hero-net" role="img" hidden></svg>
    <figcaption id="hero-caption" hidden></figcaption>
    <p class="hero-replay" hidden><button class="btn-text" type="button" id="hero-replay">Train it again</button></p>
  </figure>
</section>"""

    descriptions = {target: d for _, target, _, _, d in TOC}
    rows = ['<a class="crow fm" href="book/howto.html"><span class="ct">How to use this book</span>'
            '<span class="cd">What you need, and how to read the maths</span></a>']
    for s in sections:
        if s["data-kind"] != "part":
            continue
        label = text_of(first(r'<div class="label">(.*?)</div>', s["html"]))
        name = text_of(first(r"<h2>(.*?)</h2>", s["html"]))
        blurb = first(r'<p class="blurb">(.*?)</p>', s["html"])
        chapters = "".join(
            f'<a class="crow" href="book/{FILE[t]}"><span class="cn">{text_of(n)}</span><span class="ct">{text_of(title)}</span>'
            f'<span class="cd">{descriptions[t]}</span></a>'
            for t, n, title in re.findall(r'<a href="#([^"]+)"><span class="num">(.*?)</span><span class="t">(.*?)</span>',
                                          s["html"]))
        rows.append(f'<div class="cpart" id="{s["id"]}"><div class="cpart-head"><p class="cpart-label">{label}</p>'
                    f'<h3>{name}</h3><p class="cpart-blurb">{blurb}</p></div><div class="cpart-list">{chapters}</div></div>')
    back = []
    for cls, target, num, title, d in TOC[TOC.index(next(r for r in TOC if r[1] == "answers")):]:
        number = f'<span class="cn">{num}</span>' if num else '<span class="cn"></span>'
        back.append(f'<a class="crow" href="book/{FILE[target]}">{number}<span class="ct">{title}</span><span class="cd">{d}</span></a>')
    rows.append('<div class="cpart"><div class="cpart-head"><p class="cpart-label">At the back</p><h3>Answers and reference</h3>'
                '<p class="cpart-blurb">Worked answers to every exercise, a translator from textbook symbols, a glossary, '
                'a formula sheet and an index.</p></div><div class="cpart-list">' + "".join(back) + "</div></div>")
    contents = '<section class="home-contents" id="contents"><h2>Contents</h2>\n' + "\n".join(rows) + "\n</section>"

    copyright_paras = [p for p in re.findall(r"<p>(.*?)</p>", by_id["copyright"]["html"], re.S) if "Typeset" not in p]
    about = ('<section class="about" id="about"><h2>About this book</h2>'
             + "".join(f"<p>{p}</p>" for p in copyright_paras) + f"<p>{version}.</p></section>")
    return hero + "\n" + contents + "\n" + about


# ------------------------------------------------------------------ writing it all out

if BOOK_DIR.exists():
    for old in BOOK_DIR.glob("*.html"):
        old.unlink()

for i, s in enumerate(PAGES):
    main = chapter_html(s) + "\n" + pager(i)
    title = f"{page_title(s)} | {TITLE}"
    write_page(BOOK_DIR / FILE[s["id"]], title, main, here=s["id"], in_book=True,
               scripts=("network.js",) if s["id"] == "ch3" else ())

write_page(DOCS / "index.html", f"{TITLE}: a hands-on course in plain algebra", home_main(),
           scripts=("network.js",), body_class="home", with_sidebar=False)
place_images('<img src="../../assets/logo.svg">', "")
write_page(DOCS / "playground.html", f"The live network | {TITLE}",
           PLAYGROUND_SRC.read_text(encoding="utf-8"), here="playground", scripts=("network.js", "playground.js"),
           body_class="playground",
           description="The 2-2-2 network from Neural Networks from Scratch, training in your browser, one epoch at a time.")
(DOCS / ".nojekyll").write_text("", encoding="utf-8")

print(f"web edition: {len(PAGES)} book pages, index.html, playground.html | images: "
      + ", ".join(sorted(p.name for p in IMG_DIR.iterdir())))
