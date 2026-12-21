"""Check project-page links without requiring PyTorch, a web server or a GitHub account."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Site(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        name = attr.get("id")
        if name:
            if name in self.ids:
                raise ValueError(f"Duplicate id: {name}")
            self.ids.add(name)
        for key in ("href", "src"):
            if key in attr and not attr[key].startswith("data:"):
                self.links.append(attr[key])


def check():
    page = Site()
    page.feed((DOCS / "index.html").read_text(encoding="utf-8"))
    page.close()
    required_ids = {"project-source", "source-caption", "cases", "repair", "gaze", "results"}
    if required_ids - page.ids:
        raise ValueError(f"Missing sections: {required_ids - page.ids}")
    if not (DOCS / ".nojekyll").is_file():
        raise FileNotFoundError("Expected docs/.nojekyll for static publishing")
    for link in page.links:
        url = urlsplit(link)
        if url.scheme == "https":
            continue
        if url.scheme or url.netloc or url.path.startswith("/"):
            raise ValueError(f"Expected a project-relative URL: {link}")
        if not url.path:
            if url.fragment not in page.ids:
                raise ValueError(f"Unknown fragment: {link}")
            continue
        # When opened offline, the source button links to the repository README.
        # On github.io a script replaces this with the detected project URL.
        item = (DOCS / url.path).resolve()
        if item != ROOT / "README.md" and not item.is_relative_to(DOCS):
            raise ValueError(f"Link outside project site: {link}")
        if not item.is_file():
            raise FileNotFoundError(item)
    for i in range(1, 11):
        with (DOCS / "gifs" / f"{i:02d}.gif").open("rb") as f:
            if f.read(6) not in (b"GIF87a", b"GIF89a"):
                raise ValueError(f"Invalid GIF: {i}")
    with (DOCS / "report.pdf").open("rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError("Missing or invalid report")
    print("OK: site entry, internal links, report and 10 animations")


if __name__ == "__main__":
    check()
