"""Builds the e-book PDF from course.src.html.

Steps:
  1. Expand the maths shorthand into course.html (@w5 becomes an italic w with a small 5, @blame_o1 becomes
     "blame" with a small o1, and so on), hyphenate the prose and number the index markers.
  2. Print course.html to PDF with Microsoft Edge and find the page of every section and index marker.
  3. Fill in the page numbers of the contents, the part pages and the index, then print again.
  4. Add running heads and page numbers (roman in the front matter), page labels, bookmarks and metadata.
  5. Save the cover as cover.png, and the cover with two inside pages as preview.png for the README.

Needs Microsoft Edge and two Python packages:  pip install pymupdf pyphen
Usage, from the project folder:                python docs/course/build.py
"""
import html as htmllib
import re
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

import fitz  # PyMuPDF
import pyphen

HERE = Path(__file__).resolve().parent
SRC = HERE / "course.src.html"
HTML = HERE / "course.html"
PDF = HERE.parent / "neural-network-course.pdf"
COVER_PNG = HERE / "cover.png"
PREVIEW_PNG = HERE / "preview.png"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONTS = r"C:\Windows\Fonts"
PROFILE = tempfile.mkdtemp(prefix="book-edge-")

BOOK_TITLE = "Neural Networks from Scratch"
MM = 72 / 25.4


# ------------------------------------------------------------------ 1. source to HTML

def expand(body):
    body = re.sub(r"@(blame|slope|total)_([a-z])(\d+)", r'<span class="q">\1</span><sub><i>\2</i>\3</sub>', body)
    body = re.sub(r"@(rate|sigmoid)\b", r'<span class="q">\1</span>', body)
    body = re.sub(r"@([A-Za-z])(\d*)", lambda m: f"<i>{m.group(1)}</i>" + (f"<sub>{m.group(2)}</sub>" if m.group(2) else ""), body)
    assert "@" not in body, body[body.index("@") - 60: body.index("@") + 60]
    return body


def hyphenate(body):
    """Adds soft hyphens to long words in running text (p, li, td), so justified lines stay even."""
    dic = pyphen.Pyphen(lang="en_GB")
    out, prose, skip = [], 0, 0
    for part in re.split(r"(<[^>]+>)", body):
        if part.startswith("<"):
            m = re.match(r"<(/?)([a-zA-Z0-9]+)", part)
            if m:
                closing, tag = m.group(1) == "/", m.group(2).lower()
                if tag in ("p", "li", "td"):
                    prose += -1 if closing else 1
                elif tag in ("pre", "code", "nav", "header", "h2", "h3", "h4", "th"):
                    skip += -1 if closing else 1
            out.append(part)
        elif prose > 0 and skip == 0:
            out.append(re.sub(r"\b[A-Za-z]{7,}\b", lambda w: dic.inserted(w.group(0), "\u00ad"), part))
        else:
            out.append(part)
    assert prose == 0 and skip == 0, (prose, skip)
    return "".join(out)


def keep_short_blocks_whole(body, max_chars=440):
    """Edge ignores the widows and orphans properties, so paragraphs and list items of up to about five lines are
    never split across pages. That rules out a single stranded line at the top or bottom of a page."""
    def mark(m):
        text = re.sub(r"<[^>]+>", "", m.group(0)).replace("\u00ad", "")
        return m.group(0).replace(f"<{m.group(1)}", f"<{m.group(1)} data-nb", 1) if len(htmllib.unescape(text)) <= max_chars else m.group(0)
    return re.sub(r"<(p|li)\b[^>]*>.*?</\1>", mark, body, flags=re.S)


def number_index_markers(body):
    terms = []

    def mark(m):
        terms.append(htmllib.unescape(m.group(1)))
        return f'<span class="ix" id="ix{len(terms)}"></span>'
    return re.sub(r'<span class="ix" data-t="([^"]+)"></span>', mark, body), terms


def index_html(terms, see, page_of=None):
    """The index entries. Without page_of, every marker gets its own link (to find its page); with it, one link per page."""
    entries = OrderedDict()
    for n, term in enumerate(terms, 1):
        main, _, subterm = term.partition("!")
        entries.setdefault(main, OrderedDict()).setdefault(subterm, []).append(n)
    for main in see:
        entries.setdefault(main, OrderedDict())

    def links(ids):
        if page_of is None:
            return ", ".join(f'<a href="#ix{n}">000</a>' for n in ids)
        pages = {}
        for n in ids:
            pages.setdefault(page_of[f"ix{n}"], n)
        return ", ".join(f'<a href="#ix{n}">{folio(page)}</a>' for page, n in sorted(pages.items()))

    key = lambda t: re.sub(r"[^a-z ]", "", t.lower())
    rows, letter = [], None
    for main in sorted(entries, key=key):
        if key(main)[0].upper() != letter:
            letter = key(main)[0].upper()
            rows.append(f'<div class="ixl">{letter}</div>')
        subs = entries[main]
        if main in see:
            rows.append(f'<p>{main}, <span class="see">see</span> {see[main]}</p>')
            continue
        top = subs.get("", [])
        rows.append(f"<p>{main}" + (f", {links(top)}" if top else "") + "</p>")
        for subterm, ids in subs.items():
            if subterm:
                rows.append(f'<p class="sub">{subterm}, {links(ids)}</p>')
    return "\n".join(rows)


source = SRC.read_text(encoding="utf-8")
head, body = source.split("<body>", 1)
body, index_terms = number_index_markers(keep_short_blocks_whole(hyphenate(expand(body))))
see_refs = dict(pair.split(">") for pair in re.search(r'data-see="([^"]+)"', body).group(1).split("|"))
sections = [dict(re.findall(r'(\w[\w-]*)="([^"]*)"', attrs)) for attrs in re.findall(r"<section ([^>]+)>", body)]
INDEX_SLOT = "<!-- the build fills this in -->"


def render(index_rows, fill=None):
    doc_body = body.replace(INDEX_SLOT, index_rows)
    if fill:
        doc_body = re.sub(r'<span class="pg" data-for="([^"]+)"></span>',
                          lambda m: f'<span class="pg" data-for="{m.group(1)}">{fill(m.group(1))}</span>', doc_body)
    HTML.write_text(head + "<body>" + doc_body, encoding="utf-8")
    out = Path(PROFILE) / "book.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={PROFILE}", "--no-pdf-header-footer",
                    "--print-to-pdf-no-header", f"--print-to-pdf={out}", HTML.resolve().as_uri()],
                   check=True, capture_output=True, timeout=300)
    doc = fitz.open(out)
    pages = {name: dest["page"] for name, dest in doc.resolve_names().items()}
    # Edge only records the position of elements that something links to. The cover, title and copyright pages
    # are one page each, so a section nothing links to starts on the page after the previous section.
    for previous, section in zip([None] + sections, sections):
        if section["id"] not in pages:
            pages[section["id"]] = pages[previous["id"]] + 1 if previous else 0
    return doc, pages


# ------------------------------------------------------------------ 2. first pass: where everything lands

doc, page_of = render(index_html(index_terms, see_refs))
main_start = page_of["part1"]


def roman(n):
    out = ""
    for value, digits in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + digits, n - value
    return out


def folio(page):
    """The printed page number of a 0-based page index: roman in the front matter, none on the cover."""
    if page >= main_start:
        return str(page - main_start + 1)
    return roman(page) if page > 0 else ""


# ------------------------------------------------------------------ 3. second pass with page numbers filled in

first_pass = dict(page_of)
doc.close()
doc, page_of = render(index_html(index_terms, see_refs, first_pass),
                      fill=lambda name: folio(first_pass[name]))
moved = {k: (v, page_of.get(k)) for k, v in first_pass.items() if page_of.get(k) != v and not k.startswith("ix")}
moved.update({k: (v, page_of.get(k)) for k, v in first_pass.items() if k.startswith("ix") and page_of.get(k) != v})
assert not moved, f"pages moved after filling in the numbers: {moved}"

# ------------------------------------------------------------------ 4. running heads, page numbers, labels, bookmarks

starts = sorted((page_of.get(s["id"], 0), s) for s in sections)
regular = fitz.Font(fontfile=f"{FONTS}/segoeui.ttf")
semibold = fitz.Font(fontfile=f"{FONTS}/seguisb.ttf")
MUTED, FAINT = (0x5B / 255, 0x67 / 255, 0x78 / 255), (0x8A / 255, 0x94 / 255, 0xA3 / 255)


def draw(page, x, y, text, font, size, color, tracking=0.0, align="left"):
    widths = [font.text_length(ch, fontsize=size) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x -= {"left": 0, "right": total, "center": total / 2}[align]
    writer = fitz.TextWriter(page.rect)
    for ch, w in zip(text, widths):
        writer.append((x, y), ch, font=font, fontsize=size)
        x += w + tracking
    writer.write_text(page, color=color)


for number, page in enumerate(doc):
    page.wrap_contents()                                     # isolate Edge's graphics state from ours
    section = [s for start, s in starts if start <= number][-1]
    kind, label = section.get("data-kind"), folio(number)
    if kind in ("cover", "plain", "part") or not label:
        continue
    width, height = page.rect.width, page.rect.height
    left, right, head_y = 19 * MM, width - 19 * MM, 13.2 * MM
    if number == page_of[section["id"]]:                      # opening page: number at the foot only
        draw(page, width / 2, height - 11 * MM, label, regular, 8.5, MUTED, align="center")
        continue
    verso = (number - main_start) % 2 == 1 if number >= main_start else number % 2 == 0
    if verso:
        draw(page, left, head_y, label, semibold, 8.5, MUTED)
        draw(page, left + 10 * MM, head_y, BOOK_TITLE.upper(), regular, 6.9, FAINT, tracking=1.15)
    else:
        draw(page, right, head_y, label, semibold, 8.5, MUTED, align="right")
        draw(page, right - 10 * MM, head_y, section["data-head"].upper(), regular, 6.9, FAINT, tracking=1.15, align="right")

doc.set_page_labels([{"startpage": 0, "prefix": "Cover", "style": "", "firstpagenum": 1},
                     {"startpage": 1, "prefix": "", "style": "r", "firstpagenum": 1},
                     {"startpage": main_start, "prefix": "", "style": "D", "firstpagenum": 1}])

toc = [[1, "Cover", 1], [1, "Title page", page_of["title"] + 1]]
part = None
for start, s in starts:
    sid = s["id"]
    title = re.sub(r"<[^>]+>", "", re.search(rf'<section [^>]*id="{sid}".*?<h2>(.*?)</h2>', body, re.S).group(1))
    title = htmllib.unescape(title.replace("\u00ad", ""))
    if s.get("data-kind") == "part":
        roman_num = re.search(rf'id="{sid}".*?<div class="label">Part (\w+)</div>', body, re.S).group(1)
        toc.append([1, f"Part {roman_num}: {title}", start + 1])
        part = True
    elif s.get("data-kind") == "chapter":
        toc.append([2, f"{sid[2:]}. {title}", start + 1])
    elif s.get("data-kind") in ("front", "back"):
        name = s["data-head"].replace(" · ", ": ")
        toc.append([1, name, start + 1])
doc.set_toc(toc)
doc.set_metadata({"title": f"{BOOK_TITLE}: A Hands-On Course in Plain Algebra", "author": "Brian Lukonsolo",
                  "subject": "How a neural network learns, explained with school algebra and the Single Layer Neural Network program",
                  "keywords": "neural network, backpropagation, sigmoid, gradient descent, machine learning, Java, e-book",
                  "creator": "", "producer": ""})
catalog = doc.pdf_catalog()
doc.xref_set_key(catalog, "PageMode", "/UseOutlines")
doc.xref_set_key(catalog, "ViewerPreferences", "<</DisplayDocTitle true>>")
doc.xref_set_key(catalog, "Lang", "(en-GB)")
doc.subset_fonts()
doc.save(PDF, garbage=4, deflate=True)
doc.close()


# ------------------------------------------------------------------ 5. pictures for the README

def write_preview(book, pages, out, width_px=1800):
    """The given pages side by side on a light grey sheet, each with a soft shadow."""
    w, h = book[0].rect.width, book[0].rect.height
    gap = 28
    sheet = fitz.open()
    page = sheet.new_page(width=gap + len(pages) * (w + gap), height=h + 2 * gap)
    page.draw_rect(page.rect, color=None, fill=(0.93, 0.945, 0.96))
    for i, number in enumerate(pages):
        x = gap + i * (w + gap)
        frame = fitz.Rect(x, gap, x + w, gap + h)
        page.draw_rect(frame + (3, 4, 3, 4), color=None, fill=(0.80, 0.83, 0.87))
        page.draw_rect(frame, color=None, fill=(1, 1, 1))
        page.show_pdf_page(frame, book, number)
    zoom = width_px / page.rect.width
    page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(out)


book = fitz.open(PDF)
book[0].get_pixmap(dpi=300).save(COVER_PNG)
write_preview(book, [0, page_of["ch4"], page_of["appC"]], PREVIEW_PNG)
print(f"pages: {book.page_count} (front matter {main_start}) | written: {PDF.name}, {COVER_PNG.name}, {PREVIEW_PNG.name}")
book.close()
shutil.rmtree(PROFILE, ignore_errors=True)
print("sections:", {s['id']: folio(page_of[s['id']]) for s in sections if s['id'] in page_of})
