"""Build the website from the README and the tutorial, by default in dist/pages."""

import json
import re
import sys
import tomllib
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from shutil import copyfile
from urllib.parse import unquote, urljoin, urlsplit

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "dist/pages"
REPO = "https://github.com/shizuo-kaji/napari-cripser"
SITE = "https://shizuo-kaji.github.io/napari-cripser/"
CHAPTERS = {
    "manual": ("Manual", "README.md"),
    "tutorial": ("Tutorial", "docs/real-image.md"),
}
LANGUAGES = {"python": "Python", "sh": "Shell", "text": "Text", "bibtex": "BibTeX"}


def code_block(source, lang):
    lang = lang or "text"
    code = highlight(source, get_lexer_by_name(lang), HtmlFormatter(nowrap=True)).rstrip("\n")
    return (
        f'<div class="listing"><div class="listing-head">{LANGUAGES[lang]}'
        '<button class="copy" type="button">Copy</button></div>'
        f'<pre tabindex="0"><code>{code}</code></pre></div>\n'
    )


MD = MarkdownIt("commonmark", {"html": False}).enable("table")
MD.renderer.rules["fence"] = lambda tokens, i, *_: code_block(tokens[i].content, tokens[i].info)


def read(path):
    return MD.parse((ROOT / path).read_text(encoding="utf-8"))


def page_link(source, href):
    """Replace a link of a Markdown file by the page, image or repository file."""
    if href == SITE:
        return "index.html"
    url = urlsplit(href)
    if url.scheme or not url.path:
        return href
    path = urljoin(source, url.path)
    fragment = f"#{url.fragment}" if url.fragment else ""
    for name, (_, chapter) in CHAPTERS.items():
        if path == chapter:
            return f"{name}.html{fragment}"
    if path.startswith("docs/") and path.endswith(".png"):
        return path.replace("docs/", "images/")
    if path == "docs/retina.mp4":
        return "retina.mp4"
    if not (ROOT / path).is_file():
        raise ValueError(f"{source}: missing file {path}")
    return f"{REPO}/blob/main/{path}{fragment}"


def chapter(name, search):
    label, source = CHAPTERS[name]
    tokens = read(source)
    contents, ids = [], set()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = tokens[i + 1].content.replace("`", "")
            slug = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
            if slug in ids:
                raise ValueError(f"Duplicate heading in {source}: {heading}")
            ids.add(slug)
            token.attrSet("id", slug)
            top = token.tag == "h1"
            if top:
                title = heading
            else:
                contents.append(f'<a class="{token.tag}" href="#{slug}">{escape(heading)}</a>')
            search.append([f"{name}.html" + ("" if top else f"#{slug}"), label, heading, ""])
        if token.type == "fence":
            search[-1][3] += token.content
        for child in token.children or ():
            for key in ("href", "src"):
                if child.attrGet(key):
                    child.attrSet(key, page_link(source, child.attrGet(key)))
            if child.type in ("text", "code_inline"):
                search[-1][3] += child.content + " "
    article = MD.renderer.render(tokens, MD.options, {})
    article = article.replace("<table>", '<div class="table-scroll" tabindex="0"><table>')
    article = article.replace("</table>", "</table></div>")
    template = (HERE / "manual.html").read_text(encoding="utf-8")
    return title, template.format(contents="\n".join(contents), article=article)


def movie_figure(movies):
    """Draw the frames of both movies above their bars, on one time axis."""
    step, gap = 132, 14
    figures = []
    for movie in movies:
        (height, width), (top, left, bottom, right) = movie["shape"], movie["sheet"]
        scale = (step - gap) / width
        tall = height * scale
        parts = []
        for t, hole in enumerate(movie["holes"]):
            sheet = f"M{left} {top}H{right + 1}V{bottom + 1}H{left}Z"
            cut = "".join(f"M{a} {row}H{b + 1}V{row + 1}H{a}Z" for row, a, b in hole)
            parts.append(
                f'<g transform="translate({t * step + gap / 2:g} 0)">'
                f'<rect class="frame" width="{step - gap}" height="{tall:.1f}" rx="3"/>'
                f'<path class="sheet" transform="scale({scale:.4f})" d="{sheet}"/>'
                f'<path class="hole" transform="scale({scale:.4f})" d="{cut}"/></g>'
                f'<text x="{(t + 0.5) * step:g}" y="{tall + 20:.1f}">t = {t} · β₁ = 1</text>'
            )
        base = tall + 40
        for connect, bars in movie["bars"].items():
            hidden = "" if connect == "union" else " hidden"
            parts.append(f'<g data-bars="{connect}"{hidden}>')
            for i, (first, last) in enumerate(bars):
                a, b, y = (first + 0.5) * step, (last + 0.5) * step, base + 15 * i
                parts.append(
                    f'<path class="bar" d="M{a:g} {y:.1f}H{b:g}"/>'
                    f'<text class="ends" x="{b + 12:g}" y="{y + 4:.1f}">[{first:g}, {last:g}]</text>'
                )
            parts.append("</g>")
        text = "; ".join(
            f"{connect.title()} " + " and ".join(f"[{a:g}, {b:g}]" for a, b in bars)
            for connect, bars in movie["bars"].items()
        )
        figures.append(
            f'<div class="movie"><h3>{escape(movie["name"])}</h3>'
            f'<svg viewBox="0 0 {4 * step + 34} {base + 26:.0f}" role="img" '
            f'aria-label="Four frames with one hole each. Time bars: {text}.">'
            f"{''.join(parts)}</svg></div>"
        )
    return "\n".join(figures)


def home():
    """Fill the front page with results, examples and the version to install."""
    readme = read("README.md")
    fences = {}
    for token in readme:
        if token.type == "fence":
            fences.setdefault(token.info, token.content)
    images = {
        Path(child.attrGet("src")).stem: escape(child.content)
        for token in readme
        for child in token.children or ()
        if child.type == "image"
    }
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    released = re.fullmatch(r"[\d.]+", version)
    source = "napari-cripser" if released else f"git+{REPO}"
    note = "" if released else "The plugin isn’t on PyPI yet, so pip installs it from GitHub."
    demo = (HERE / "demo.json").read_text(encoding="utf-8").strip()
    page = (HERE / "index.html").read_text(encoding="utf-8")
    manifest = (ROOT / "src/napari_cripser/napari.yaml").read_text(encoding="utf-8")
    for sample in re.findall(r"display_name: (.+)", manifest.split("sample_data:")[1]):
        if f">{sample}<" not in page:
            raise ValueError(f"The front page does not list the sample {sample}")
    return page.format(
        **{name: images[name] for name in ("compare", "map", "series", "explorer")},
        install=f'python -m pip install "napari[pyqt6]" {source}',
        note=note,
        demo=demo.replace("<", r"\u003c"),
        movies=movie_figure(json.loads(demo)["movies"]),
        example=code_block(fences["python"], "python"),
        citation=code_block(fences["bibtex"], "bibtex"),
    )


class Links(HTMLParser):
    """Collect the ids and the local links of one page."""

    def __init__(self, name, html):
        super().__init__()
        self.name, self.ids, self.links = name, set(), []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                if value in self.ids:
                    raise ValueError(f"{self.name}: duplicate id {value}")
                self.ids.add(value)
            if key in ("src", "href", "poster"):
                url = urlsplit(value)
                if not url.scheme and not url.netloc:
                    self.links.append(url)


def check_links(pages):
    for name, page in pages.items():
        for link in page.links:
            target = unquote(link.path) or name
            if target not in pages and not (OUT / target).is_file():
                raise ValueError(f"{name}: missing file {target}")
            if link.fragment and unquote(link.fragment) not in pages[target].ids:
                raise ValueError(f"{name}: missing anchor {link.geturl()}")
    return sum(len(page.links) for page in pages.values())


def build():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for path in (ROOT / "docs").glob("*.png"):
        copyfile(path, OUT / "images" / path.name)
    copyfile(ROOT / "docs/retina.mp4", OUT / "retina.mp4")
    for filename in ("site.css", "site.js", "viewer.js", "mark.svg", "poster.jpg"):
        copyfile(HERE / filename, OUT / filename)
    shell = (HERE / "shell.html").read_text(encoding="utf-8")
    search, pages = [], {}
    for name in ("index", *CHAPTERS):
        if name == "index":
            title = "CubicalRipser Explorer · Persistent homology in napari"
            description = (
                "A napari plugin that links persistence diagrams to the pixels and voxels where "
                "components, loops and cavities appear and disappear."
            )
            content = home()
        else:
            heading, content = chapter(name, search)
            title = f"{CHAPTERS[name][0]} · CubicalRipser Explorer"
            description = (
                f"{heading}. {CHAPTERS[name][0]} of the napari plugin for persistent homology."
            )
        filename = f"{name}.html"
        html = shell.format(
            title=escape(title),
            description=escape(description),
            content=content,
            page=name,
            path="" if name == "index" else filename,
            repo=REPO,
            site=SITE,
        )
        (OUT / filename).write_text(html, encoding="utf-8", newline="\n")
        pages[filename] = Links(filename, html)
    data = json.dumps(search, ensure_ascii=False, separators=(",", ":"))
    (OUT / "search-index.js").write_text(f"window.manualIndex = {data};\n", encoding="utf-8")
    count = check_links(pages)
    print(f"Wrote {len(pages)} pages to {OUT} and checked {count} local links.")


if __name__ == "__main__":
    build()
