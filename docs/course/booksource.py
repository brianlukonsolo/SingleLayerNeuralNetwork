"""Reads the book's source, course.src.html. Shared by the PDF build (build.py) and the web build (build_web.py)."""
import html as htmllib
import re
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "course.src.html"
INDEX_SLOT = "<!-- the build fills this in -->"


def read():
    """The source split into its head (up to <body>) and its body."""
    head, body = SRC.read_text(encoding="utf-8").split("<body>", 1)
    return head, body


def expand(body):
    """Expands the maths shorthand: @w5 becomes an italic w with a small 5, @blame_o1 becomes "blame" with a small
    o1, and @rate and @sigmoid become upright words."""
    body = re.sub(r"@(blame|slope|total)_([a-z])(\d+)", r'<span class="q">\1</span><sub><i>\2</i>\3</sub>', body)
    body = re.sub(r"@(rate|sigmoid)\b", r'<span class="q">\1</span>', body)
    body = re.sub(r"@([A-Za-z])(\d*)", lambda m: f"<i>{m.group(1)}</i>" + (f"<sub>{m.group(2)}</sub>" if m.group(2) else ""), body)
    assert "@" not in body, body[body.index("@") - 60: body.index("@") + 60]
    return body


def number_index_markers(body):
    """Gives every index marker an id (ix1, ix2, ...) and returns the body with the list of their terms."""
    terms = []

    def mark(m):
        terms.append(htmllib.unescape(m.group(1)))
        return f'<span class="ix" id="ix{len(terms)}"></span>'
    return re.sub(r'<span class="ix" data-t="([^"]+)"></span>', mark, body), terms


def see_references(body):
    """The index's cross-references, such as "Loss, see Error": {"Loss": "Error", ...}."""
    return dict(pair.split(">") for pair in re.search(r'data-see="([^"]+)"', body).group(1).split("|"))


def sections(body):
    """The attributes of every <section>, in order, as dicts such as {"id": "ch4", "data-kind": "chapter", ...}."""
    return [dict(re.findall(r'(\w[\w-]*)="([^"]*)"', attrs)) for attrs in re.findall(r'<section ((?:[^>"]|"[^"]*")+)>', body)]


def index_html(terms, see, links):
    """The index entries in alphabetical order, under letter headings. links(marker_numbers) returns the HTML of the
    links for one entry, so each build decides what a link shows (a page number in the PDF, a chapter on the web)."""
    entries = OrderedDict()
    for n, term in enumerate(terms, 1):
        main, _, subterm = term.partition("!")
        entries.setdefault(main, OrderedDict()).setdefault(subterm, []).append(n)
    for main in see:
        entries.setdefault(main, OrderedDict())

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
