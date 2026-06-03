from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from src.nvidia_client import NvidiaClient
from src.parser import parse

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("src.nvidia_client").setLevel(logging.DEBUG)
console = Console()

res = parse(
    Path("docs/patient 2 (1).pdf"),
    NvidiaClient(),
)

# Show failed pages summary
failed = [p for p in res if p.extraction_error]
if failed:
    console.rule("[bold red]FAILED PAGES[/bold red]")
    for p in failed:
        err = p.extraction_error or ""
        raw_snippet = ""
        if "Last raw output (" in err or "Raw (" in err:
            raw_snippet = err[-200:] if len(err) > 200 else err
        console.print(f"[red]Page {p.page_number}:[/red] {err[:100]}...")
    console.print()

res = res[13]
console.rule(f"[bold]HEADING: {res.get('heading')}[/bold]")
console.print()

console.rule("[bold]BODY MARKDOWN (rendered)[/bold]")
body = res.get("body_markdown") or ""
if body.strip():
    console.print(Markdown(body))
else:
    console.print("[dim](empty)[/dim]")
console.print()

console.rule("[bold]TABLES[/bold]")
for i, t in enumerate(res.get("tables", [])):
    caption = t.get("caption") or "(no caption)"
    md = t.get("markdown") or ""
    console.print(f"\n[cyan]table[{i}] {caption}[/cyan]  cols={len(t.get('columns', []))}  rows={len(t.get('rows', []))}")
    if md.strip():
        console.print(Markdown(md))
console.print()

console.rule("[bold]IMAGES[/bold]")
for i, im in enumerate(res.get("images", [])):
    console.print(f"\n[magenta]image[{i}][/magenta]  kind={im.get('kind')!r}  bbox={im.get('bbox_xyxy')!r}")
    console.print(f"  {im.get('description')!r}")