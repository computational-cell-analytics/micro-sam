import re
import glob
import os
import shutil
import argparse
import warnings
from pathlib import Path

import pdoc
import pdoc.web
import pdoc.search
import pdoc.extract

from bs4 import BeautifulSoup, NavigableString, Tag
from markupsafe import Markup, escape

THEME = Path(__file__).parent / "doc" / "theme"
GUIDE = THEME.parent / "guide"
HIPPO = THEME.parents[1] / "scripts" / "web_app" / "previews" / "hippo.svg"
STATIC_FOLDERS = [THEME / "assets", THEME.parent / "gifs", THEME.parent / "logo" / "v2"]
DOC_URL = "https://computational-cell-analytics.github.io/micro-sam/micro_sam.html"
CONTENT_TYPES = {
    ".css": "text/css", ".js": "application/javascript", ".svg": "image/svg+xml",
    ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif", ".ico": "image/x-icon",
}

INK, PURPLE, TEAL, OCHRE, CORAL = "#221D33", "#3F3378", "#237A62", "#8A661A", "#B54A2E"

# The entries of the navigation: the label, the id of the first chapter and the color. None is a separator.
NAVIGATION = [
    ("Overview", "segment-anything-for-microscopy-2", INK),
    ("Installation", "installation", INK),
    ("First steps", "annotation-tools", INK),
    None,
    ("Segmentation", "segmentation-annotator", PURPLE),
    ("Tracking", "tracking-annotator", TEAL),
    ("Classifiers", "classifiers", OCHRE),
    ("Batch", "batch-annotator", CORAL),
    None,
    ("CLI", "using-the-command-line-interface-cli", INK),
    ("Python", "using-the-python-library", INK),
    ("Models", "finetuned-models", INK),
    ("FAQ", "faq", INK),
    ("Contribute", "contribution-guide", INK),
    ("API", "api-reference", INK),
]

# The chapters in the order of the page. 'id' is the id of the heading in the markdown files, and 'nav' is the entry
# in the navigation. 'headings' merges several headings into one chapter. A chapter without a heading has a 'title'.
# 'template' is the layout in doc/theme/templates/chapters. The markdown file with this name in doc/guide has the text.
CHAPTERS = [
    dict(id="segment-anything-for-microscopy-2", nav="segment-anything-for-microscopy-2", template="overview.html"),
    dict(
        id="installation", nav="installation", kicker="Setup", template="installation.html",
    ),
    dict(
        id="annotation-tools", nav="annotation-tools", kicker="Basics", template="first_steps.html",
    ),
    dict(
        id="segmentation-annotator", nav="segmentation-annotator", kicker="Tool 1 of 5", color=PURPLE, view="seg",
        template="segmentation.html",
    ),
    dict(
        id="tracking-annotator", nav="tracking-annotator", kicker="Tool 2 of 5", color=TEAL, view="trk",
        template="tracking.html",
    ),
    dict(
        id="classifiers", nav="classifiers", kicker="Tools 3 and 4 of 5", color=OCHRE, view="cls",
        title="Object and Pixel Classifier", headings=["object-classifier", "pixel-classifier"],
        template="classifiers.html",
    ),
    dict(
        id="batch-annotator", nav="batch-annotator", kicker="Tool 5 of 5", color=CORAL, view="batch",
        template="batch.html",
    ),
    dict(
        id="using-the-command-line-interface-cli", nav="using-the-command-line-interface-cli", kicker="Reference",
        template="command_line.html",
    ),
    dict(
        id="using-the-python-library", nav="using-the-python-library", kicker="Reference",
    ),
    dict(
        id="finetuned-models", nav="finetuned-models", kicker="Reference", template="models.html",
    ),
    dict(
        id="apg", nav="finetuned-models", kicker="Reference", title="Automatic segmentation: AMG, AIS and APG",
        template="apg.html",
    ),
    dict(
        id="faq", nav="faq", kicker="Support", questions=True,
    ),
    dict(
        id="reporting-a-problem", nav="faq", kicker="Support", title="Reporting a problem", template="report.html",
    ),
    dict(
        id="community-data-submissions", nav="contribution-guide", kicker="Community",
    ),
    dict(
        id="contribution-guide", nav="contribution-guide", kicker="Community",
    ),
    dict(
        id="api-reference", nav="api-reference", kicker="Reference", title="API reference", template="api.html",
    ),
]

API_GROUPS = [
    ("micro_sam.v2", "SAM2 and μSAM2", "The current version"),
    ("micro_sam.sam_annotator", "Annotation tools", "The napari plugin"),
    ("micro_sam.models", "Shared models", "Encoders and finetuning blocks"),
    ("micro_sam.v1", "SAM1", "The previous version"),
    ("micro_sam", "Shared functionality", "Used by all versions"),
]

KEYS = r"(?:Ctrl|Shift|Alt|Left|Right|[A-Z])"
# The labels in the user interface. The documentation shows them in bold and not as code.
UI_LABELS = {
    "Add Class", "Add lines", "Add path", "Add points", "Add polygons lasso", "Add polylines", "Add rectangles",
    "Advanced Models", "Advanced Settings", "All Frames", "Annotate Images", "Apply to All Frames", "Apply to Volume",
    "Automatic Segmentation", "Automatic Tracking", "Batch Annotator", "Batched", "Cache Automatic Segmentation State",
    "Classification Settings", "Clear Annotations", "Commit", "Compute Embeddings", "Continue Annotation",
    "Custom Weights Path", "Embedding Settings", "Embeddings Save Path", "Export", "Export Classifier", "File",
    "HeLa 2d example data", "Image Dimensions", "Image series example data", "Input", "Input Folder",
    "Keep Classifier", "Key", "Load Classifier", "Microscopy", "Mitochondria (EM)", "Mode", "Model", "Model Size",
    "Natural Images", "Next Image", "Nuclei (EM)", "Object Classifier", "Open Sample", "Output Folder", "Overlap X",
    "Overlap Y", "Pixel Classifier", "Plugins", "Precompute All Embeddings", "Predict", "Previous Image", "Prompt",
    "Save Selected Layers...", "Segment Anything for Microscopy", "Segment Anything for Microscopy 2",
    "Segment Object", "Segmentation", "Segmentation Annotator", "Segmentation Key", "Selected Layers", "Settings",
    "Sharp", "Show Features", "Task", "Tile X", "Tile Y", "Tiling", "Track ID", "Track Object", "Track State",
    "Track Timeseries", "Tracking Annotator", "Tracking sample dataset", "Train and Predict", "Upsampling",
    "Volume Propagation Settings",
}


def check_docs_completeness():
    """@private
    All markdown and RST documentation files **SHOULD** be included in the module
    docstring at micro_sam/__init__.py
    """
    import micro_sam

    # We don't search in subfolders anymore, to allow putting additional documentation
    # (e.g. for bioimage.io models) that should not be included in the main documentation here.
    markdown_doc_files = glob.glob("doc/*.md", recursive=True)
    rst_doc_files = glob.glob("doc/*.rst", recursive=True)
    # The BAND documentation is hidden until it is updated.
    all_doc_files = [f for f in markdown_doc_files + rst_doc_files if os.path.basename(f) != "band.md"]
    missing_from_docs = [f for f in all_doc_files if os.path.basename(f) not in micro_sam.__doc__]
    if len(missing_from_docs) > 0:
        warnings.warn(
            "Documentation files missing! Please add include statements "
            "to the docstring in micro_sam/__init__.py for every file, eg:"
            "'.. include:: ../doc/filename.md'. "
            "List of missing files: "
            f"{missing_from_docs}"
        )


def style_links(soup):
    """Remove links without a target, and keep links to the start page inside the page."""
    for link in soup.find_all("a"):
        href = link.get("href")
        if not href:
            link.unwrap()
        elif href.startswith(f"{DOC_URL}#"):
            link["href"] = href[len(DOC_URL):]


def split_chapters(html):
    """Split the documentation into chapters and rows at its headings.

    Each h1 starts a chapter. An h2 starts a row, or a chapter if `CHAPTERS` contains it.
    In such a chapter, an h3 starts a row.

    Args:
        html: The HTML of the documentation.

    Returns:
        A dictionary that maps the id of each chapter to its title and its rows.
    """
    own_chapters = {heading for chapter in CHAPTERS for heading in chapter.get("headings", [chapter["id"]])}
    chapters, parent, current = {}, None, None
    soup = BeautifulSoup(html, "html.parser")
    style_links(soup)
    for node in list(soup.children):
        name = node.name if isinstance(node, Tag) else None
        starts_chapter = name == "h1" or (name == "h2" and node["id"] in own_chapters)
        if starts_chapter:
            current = {"title": node.decode_contents(), "nested": name == "h2", "rows": []}
            chapters[node["id"]] = current
            parent = current if name == "h1" else parent
        elif name == "h2" or (name == "h3" and current["nested"]):
            current = parent if name == "h2" else current
            current["rows"].append({"id": node["id"], "title": node.decode_contents(), "nodes": []})
        elif isinstance(node, Tag):
            if not current["rows"]:
                current["rows"].append({"id": None, "title": None, "nodes": []})
            current["rows"][-1]["nodes"].append(node)
    return chapters


def new_tag(name, content="", **attributes):
    attributes = {key.rstrip("_").replace("_", "-"): value for key, value in attributes.items()}
    tag = BeautifulSoup("", "html.parser").new_tag(name, attrs=attributes)
    for node in list(BeautifulSoup(content, "html.parser").children):
        tag.append(node)
    return tag


def style_inline_code(soup):
    """Show keys as keys and the labels of the user interface in bold."""
    for code in soup.find_all("code"):
        text = code.get_text()
        if code.find_parent("pre") is not None:
            continue
        if re.fullmatch(rf"{KEYS}(?: \+ {KEYS})*", text):
            code.replace_with(*new_tag("span", " ".join(f"<kbd>{key}</kbd>" for key in text.split(" + "))).contents)
        elif text in UI_LABELS or text.startswith(("Plugins -> ", "File -> ")):
            code.replace_with(new_tag("span", str(escape(text.replace("->", ">"))), class_="ui"))


def style_code_blocks(soup):
    """Show code blocks as terminals with a copy button."""
    for block in soup.select("div.pdoc-code"):
        is_python = re.search(r"^(from|import) ", block.get_text(), flags=re.M) is not None
        title, label = ("Python", "Copy code") if is_python else ("Terminal", "Copy commands")
        top = f'<div class="term-top"><span>{title}</span><button type="button" data-copy>{label}</button></div>'
        term = new_tag("div", top, class_=f"term {'python' if is_python else 'shell'}")
        block.replace_with(term)
        pre = block.pre.extract()
        pre["tabindex"] = "0"
        term.append(pre)


def style_images(soup):
    """Show images as figures that a click enlarges, and links to videos as videos."""
    for image in soup.find_all("img"):
        source = image["src"]
        size = {"width": image["width"]} if image.get("width") else {}
        alt = image.get("alt", "")
        alt = "Screenshot" if alt in ("", "image") else alt
        button = new_tag("button", type="button", class_="zoomable", aria_label=f"Enlarge: {alt}")
        image.replace_with(button)
        button.append(new_tag("img", src=source, alt=alt, loading="lazy", **size))
    for paragraph in soup.find_all("p"):
        buttons = paragraph.find_all("button", class_="zoomable", recursive=False)
        if buttons and not paragraph.get_text(strip=True):
            paragraph.name = "div"
            paragraph["class"] = "gallery" if len(buttons) > 1 else "figure"
    for link in soup.find_all("a"):
        if link.get_text() == link["href"] and "/micro-sam/assets/" in link["href"]:
            video = new_tag("video", controls="", preload="metadata", src=link["href"])
            link.insert_before(video)
            link.string = "Open the video in a new tab"
            link["target"] = "_blank"


def style_lists(soup):
    """Show lists that explain one term per item as definition lists."""
    for items in soup.find_all("ul"):
        entries = []
        for item in items.find_all("li", recursive=False):
            contents = [node for node in (item.p or item).contents if str(node).strip()] if item.contents else []
            is_entry = len(contents) > 1 and contents[0].name == "code" and str(contents[1]).startswith(": ")
            entries.append(contents if is_entry and item.p is None else None)
        if len(entries) < 3 or None in entries:
            continue
        width = max(len(contents[0].get_text()) for contents in entries)
        definitions = new_tag("dl", class_="layerlist" if width <= 20 else "layerlist stacked")
        items.replace_with(definitions)
        for term, separator, *rest in entries:
            row, value = new_tag("div"), new_tag("dd")
            row.append(new_tag("dt"))
            row.dt.append(term)
            row.append(value)
            definitions.append(row)
            text = str(separator)[2:]
            for node in [NavigableString(text[:1].upper() + text[1:]), *rest]:
                value.append(node)


def style_notes(soup):
    """Show notes as callouts."""
    for quote in soup.find_all("blockquote"):
        quote.name = "div"
        quote["class"] = "callout"
    for paragraph in soup.find_all("p"):
        is_note = re.match(r"(NOTE|HINT|IMPORTANT|Note)\b", paragraph.get_text())
        if is_note and paragraph.find_parent(class_="callout") is None and paragraph.find_parent("li") is None:
            paragraph["class"] = "callout"


def style_questions(soup):
    """Show each h3 and its answer as a question that a click opens."""
    for heading in soup.find_all("h3"):
        answer = new_tag("div", class_="answer")
        for node in list(heading.next_siblings):
            if isinstance(node, Tag) and node.name == "h3":
                break
            answer.append(node.extract())
        number, _, _ = heading.get_text().partition(".")
        text = re.sub(rf"^{number}\.\s*", "", heading.decode_contents())
        question = new_tag("details", class_="question", id=heading["id"])
        title = f'<summary><span class="n">{number}</span><h4>{text}</h4></summary>'
        for node in [*new_tag("div", title).contents, answer]:
            question.append(node)
        heading.replace_with(question)


def style_row(nodes, questions=False):
    """Convert the HTML of one row to the components of the theme.

    Args:
        nodes: The HTML nodes of the row.
        questions: Whether each h3 is a question of the FAQ.

    Returns:
        The HTML for the body of the row.
    """
    soup = BeautifulSoup("".join(str(node) for node in nodes), "html.parser")
    style_code_blocks(soup)
    style_inline_code(soup)
    style_images(soup)
    style_notes(soup)
    style_lists(soup)
    if questions:
        style_questions(soup)
    for old, new in (("h4", "h5"), ("h3", "h4")):
        for heading in soup.find_all(old):
            if heading.find_parent("summary") is None:
                heading.name = new
    return Markup(soup)


def split_term(item):
    """Split a list item of the form `term: text` into the nodes of the term and the nodes of the text."""
    nodes = list((item.p or item).contents)
    while nodes and not str(nodes[0]).strip():
        nodes.pop(0)
    for i, node in enumerate(nodes):
        if isinstance(node, NavigableString) and node.strip():
            is_term = i > 0 and node.startswith(": ")
            return (nodes[:i], [NavigableString(node[2:]), *nodes[i + 1:]]) if is_term else None


def style_guide_list(items, layout):
    """Convert a list in the guide to a component of the theme. The form of the items selects the component."""
    entries = items.find_all("li", recursive=False)
    terms = [split_term(item) for item in entries]
    if None in terms:
        items["class"] = layout or "donelist"
        for item in entries:
            text = new_tag("span", item.decode_contents())
            item.clear()
            item.append(text)
    elif terms[0][0][0].name == "kbd":
        shortcuts = new_tag("p", class_="keyline") if layout is None else new_tag("ul")
        for keys, label in terms:
            keys, label = "".join(str(node) for node in keys), "".join(str(node) for node in label)
            if layout is None:
                shortcuts.append(new_tag("span", f"{keys} {label}"))
            else:
                shortcuts.append(new_tag("li", f"<span>{label}</span><span>{keys}</span>"))
        items.replace_with(shortcuts)
    elif terms[0][0][0].name == "a":
        items["class"] = "links"
        for item, (link, text) in zip(entries, terms):
            item.clear()
            item.extend([*link, new_tag("span", "".join(str(node) for node in text))])
    else:
        is_mode = terms[0][0][0].name == "code"
        definitions = new_tag("dl", class_=layout or ("modes" if is_mode else "fields"))
        for term, text in terms:
            term = "".join(str(node) if is_mode else node.decode_contents() for node in term if isinstance(node, Tag))
            text = "".join(str(node) for node in text)
            definitions.append(new_tag("div", f"<dt>{term}</dt><dd>{text}</dd>"))
        items.replace_with(definitions)


def style_guide_steps(steps):
    """Convert a numbered list in the guide to steps with one screenshot for each step.

    Each item starts with the title of the step in bold and ends with its screenshot. The alternative text of the
    screenshot describes it, and its title is the caption.
    """
    items = steps.find_all("li", recursive=False)
    for i, item in enumerate(items):
        image, title = item.img.extract(), item.b.extract()
        title.string = title.get_text().rstrip(".")
        button = new_tag("button", type="button", aria_pressed="true" if i == 0 else "false")
        button["data-src"], button["data-alt"], button["data-caption"] = image["src"], image["alt"], image["title"]
        button.append(new_tag("span", str(i + 1), class_="n"))
        button.append(new_tag("span", f'{title}<span class="d">{item.decode_contents().strip()}</span>'))
        item.clear()
        item.append(button)
        if i == 0:
            first = image
    steps["class"] = "cls-steps"
    panel = new_tag("div", class_="panel grid57 clsbox stepper")
    steps.wrap(panel)
    steps.wrap(new_tag("div"))
    panel.append(new_tag("figure", (
        f'<button type="button" class="shotbtn" aria-label="Enlarge screenshot"><img src="{first["src"]}" '
        f'alt="{first["alt"]}" width="2048" height="1286"></button>'
        f'<figcaption><span class="cap">Step 1 of {len(items)}. {first["title"]}</span>'
        "<span>Click to enlarge</span></figcaption>"
        '<div class="stepnav"><button class="kbtn" data-step="-1" type="button" disabled>Previous step</button>'
        '<button class="kbtn main" data-step="1" type="button">Next step</button></div>'
    ), class_="shot"))


def style_guide_row(html, layout=None):
    """Convert the HTML of one section in the guide to the components of the theme.

    Args:
        html: The HTML of the section.
        layout: The CSS class for the lists in this section, 'keys' for groups of shortcuts, or 'steps' for a
            numbered list with screenshots. By default, the form of the list items selects the layout.

    Returns:
        The HTML for the body of the row.
    """
    soup = BeautifulSoup(html, "html.parser")
    style_links(soup)
    style_code_blocks(soup)
    style_inline_code(soup)
    if layout != "steps":
        style_images(soup)
    style_notes(soup)
    for text in soup.find_all("strong"):
        text.name = "b"
    if layout == "steps":
        style_guide_steps(soup.ol)
        return Markup(str(soup).strip())
    for key in soup.find_all("kbd"):
        key.string = {"Left": "\u2190", "Right": "\u2192"}.get(key.get_text(), key.get_text())
    for table in soup.find_all("table"):
        table.wrap(new_tag("div", class_="tablewrap"))
    for steps in soup.find_all("ol"):
        steps["class"] = layout or "num"
        for item in steps.find_all("li", recursive=False):
            for prompts in item.find_all("ul"):
                prompts["class"] = "ptypes"
                for prompt in prompts.find_all("li"):
                    name = prompt.b.get_text().strip(".").lower()
                    icon = f'<svg viewBox="0 0 30 30" aria-hidden="true"><use href="#prompt-{name}"></use></svg>'
                    content = new_tag("div", f"{icon}<span>{prompt.decode_contents()}</span>", class_="ptype")
                    prompt.clear()
                    prompt.append(content)
            content = new_tag("div", item.decode_contents())
            item.clear()
            item.append(content)
    for items in soup.find_all("ul"):
        if items.get("class") is None:
            style_guide_list(items, layout)
    if layout == "keys":
        groups = new_tag("div", class_="keys")
        for heading in soup.find_all("h3"):
            shortcuts = heading.find_next_sibling("ul")
            group = new_tag("div", f"<h4>{heading.decode_contents()}</h4>")
            group.append(shortcuts.extract())
            groups.append(group)
            heading.decompose()
        soup.append(groups)
    return Markup(str(soup).strip())


def read_guide(name):
    """Read a markdown file of the guide.

    Args:
        name: The name of the file in doc/guide, without the extension.

    Returns:
        The HTML of the text before the first section.
        A dictionary that maps the id of each section to its title, its note and its HTML.
    """
    text = (GUIDE / f"{name}.md").read_text(encoding="utf-8")
    preface, *parts = re.split(r"^## (.+?) \{#([\w-]+)\}[ \t]*$", text, flags=re.M)
    sections = {}
    for title, row_id, body in zip(parts[::3], parts[1::3], parts[2::3]):
        note = re.match(r"\s*\*([^*\n]+)\*[ \t]*(?:\n|$)", body)
        body = body if note is None else body[note.end():]
        html = pdoc.render_helpers.to_html(body)
        note = "" if note is None else note[1]
        sections[row_id] = {"id": row_id, "title": title, "note": note, "html": html}
    return pdoc.render_helpers.to_html(preface), sections


def module_summary(module):
    """Get the first sentence of the module docstring, or the names of its public members."""
    text = re.sub(r"\s+", " ", module.docstring.replace("@private", "").strip().split("\n\n")[0])
    if text and not text.startswith(".. include"):
        return Markup(re.sub(r"`([^`]+)`", r"<code>\1</code>", str(escape(re.split(r"(?<=\.) ", text)[0]))))
    members = [member for member in module.own_members if not member.name.startswith("_")]
    names = [member.name for member in members if member.kind in ("class", "function")]
    return ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")


def get_api_groups(all_modules):
    """Sort the modules into the groups of the API reference."""
    groups = [{"prefix": prefix, "title": title, "note": note, "modules": []} for prefix, title, note in API_GROUPS]
    internal = {"prefix": None, "title": "Internal modules", "note": "Can change without notice", "modules": []}
    for name in all_modules:
        if name == "micro_sam":
            continue
        module = {"name": name, "url": name.replace(".", "/") + ".html", "summary": module_summary(all_modules[name])}
        is_internal = any(part.startswith("_") for part in name.split("."))
        group = next(group for group in groups if f"{name}.".startswith(f"{group['prefix']}."))
        (internal if is_internal else group)["modules"].append(module)
    return [*groups, internal]


def render_chapter(chapter, source, **context):
    """Render one chapter.

    Args:
        chapter: The entry of the chapter in `CHAPTERS`.
        source: The title and the rows of the chapter from the markdown files.
        context: Additional variables for the template.

    Returns:
        The HTML of the chapter.
    """
    rows = {row["id"]: row for row in source["rows"]}

    def take(row_id=None):
        return [rows.pop(row_id)] if row_id in rows else []

    def rest():
        remaining = list(rows.values())
        rows.clear()
        return remaining

    name = chapter.get("template", "default.html")
    has_guide = (GUIDE / name).with_suffix(".md").exists()
    preface, sections = read_guide(Path(name).stem) if has_guide else ("", {})
    facts = style_guide_row(preface, layout="facts")
    introductions = read_guide("introductions")[1]

    def guide(row_id, layout=None):
        if row_id not in sections:
            raise ValueError(f"The text for {name} in {GUIDE} has no section '{row_id}'. Add a heading with this id.")
        section = sections.pop(row_id)
        return {**section, "body": style_guide_row(section["html"], layout), "is_guide": True}

    template = pdoc.render.env.get_template(f"chapters/{name}")
    lede = style_guide_row(introductions[chapter["id"]]["html"]) if chapter["id"] in introductions else ""
    chapter = {"color": INK, "title": Markup(source["title"]), "lede": lede, "facts": facts, **chapter}
    html = template.render(chapter=chapter, take=take, rest=rest, guide=guide, **context)
    if rows or sections:
        missing = [*rows, *sections]
        warnings.warn(f"The template of the chapter {chapter['id']} does not show the rows {missing}.")
    return Markup(html)


def render_guide(html, all_modules):
    """Render all chapters of the start page.

    Args:
        html: The HTML of the documentation.
        all_modules: All modules in the documentation.

    Returns:
        The HTML of the start page.
    """
    sources = split_chapters(html)
    known = {heading for chapter in CHAPTERS for heading in chapter.get("headings", [chapter["id"]])}
    chapters = list(CHAPTERS)
    for name in sources:
        if name not in known:
            warnings.warn(f"The chapter {name} is not in CHAPTERS. It gets the default layout.")
            chapters.insert(-1, dict(id=name, nav="faq", kicker="Reference"))

    output = []
    for chapter in chapters:
        questions = chapter.get("questions", False)
        source = {"title": chapter.get("title", ""), "rows": []}
        if "headings" in chapter:
            for name in chapter["headings"]:
                nodes = [node for row in sources[name]["rows"] for node in row["nodes"]]
                source["rows"].append({"id": name, "title": sources[name]["title"], "nodes": nodes})
        else:
            source = sources.get(chapter["id"], source)
        rows = [
            {"id": row["id"], "title": Markup(row["title"] or ""), "body": style_row(row["nodes"], questions)}
            for row in source["rows"]
        ]
        source = {"title": source["title"], "rows": rows}
        output.append(render_chapter(chapter, source, api_groups=lambda: get_api_groups(all_modules)))
    return Markup("\n").join(output)


def make_search_index(all_modules, is_public, default_docformat):
    """Extend the search index of pdoc with one entry for each section of the start page."""
    documents = pdoc.search.make_index(all_modules, is_public, default_docformat)
    documents = [document for document in documents if document["fullname"] != "micro_sam"]
    module = all_modules["micro_sam"]
    html = pdoc.render_helpers.to_html(pdoc.render_helpers.to_markdown(module.docstring, module, default_docformat))
    soup = BeautifulSoup(html, "html.parser")
    for image in soup.find_all("img"):
        image.decompose()
    for node in soup.children:
        if not isinstance(node, Tag):
            continue
        if node.name in ("h1", "h2", "h3", "h4"):
            entry = {"fullname": f"micro_sam#{node['id']}", "modulename": "micro_sam", "qualname": node["id"]}
            documents.append({**entry, "kind": "guide", "title": node.get_text(), "doc": str(node)})
        else:
            documents[-1]["doc"] += str(node)
    return documents


def read_hippo():
    """Read the hippo of the web app, so that the documentation and the web app show the same hippo.

    Returns:
        The SVG elements of the hippo with a closed mouth. 'data-open' has the shape for the open mouth.
    """
    soup = BeautifulSoup(HIPPO.read_text(encoding="utf-8"), "html.parser")
    hippo = soup.find("g", transform="translate(274.4 0) scale(-1 1)").g.g
    hippo.find("circle").parent["transform"] = "translate(0 0)"
    for part in hippo.find_all("path", recursive=False):
        animation = part.find(begin="bite")
        if animation is None:
            part["class"] = "two"
        else:
            shape = animation["values"].split(";")[1]
            part["data-open"] = shape if animation["attributename"] == "d" else f"translate({shape})"
    for animation in hippo.find_all(["animate", "animatetransform"]):
        animation.decompose()
    return Markup(hippo.decode_contents().strip())


def configure_theme():
    version = {}
    exec((Path(__file__).parent / "micro_sam" / "__version__.py").read_text(), version)
    pdoc.render.configure(docformat="google", template_directory=THEME / "templates")
    pdoc.render.make_index = make_search_index
    # Keep local images as separate files. pdoc writes them into the HTML, which makes the page slow to load.
    pdoc.docstrings.embed_images = lambda text, source_file: text
    pdoc.render.env.filters["guide"] = render_guide
    pdoc.render.env.globals.update(navigation=NAVIGATION, version=version["__version__"], hippo=read_hippo())


class ThemeHandler(pdoc.web.DocHandler):
    """Serve the static folders in addition to the pages of pdoc."""

    # The server handles one connection at a time, so an idle connection of the browser must not block it.
    timeout = 1

    def do_GET(self):
        name = self.path.split("?", 1)[0].lstrip("/")
        folder = next((folder for folder in STATIC_FOLDERS if name.startswith(f"{folder.name}/")), None)
        path = None if folder is None else (folder.parent / name).resolve()
        if path is None or not path.is_relative_to(folder) or not path.is_file():
            return super().do_GET()
        self.send_response(200)
        self.send_header("content-type", CONTENT_TYPES[path.suffix])
        self.end_headers()
        self.wfile.write(path.read_bytes())


def watch_docs():
    """Make the live reload of pdoc also notice changes to the markdown files and to the theme."""
    module_mtime = pdoc.extract.module_mtime

    def docs_mtime(module_name):
        files = [*THEME.parent.glob("*.md"), *GUIDE.glob("*.md"), *filter(Path.is_file, THEME.rglob("*"))]
        return max([module_mtime(module_name) or 0] + [path.stat().st_mtime for path in files])

    pdoc.extract.module_mtime = docs_mtime


def serve(port):
    watch_docs()
    with pdoc.web.DocServer(("localhost", port), ["micro_sam"]) as server:
        server.RequestHandlerClass = ThemeHandler
        url = f"http://localhost:{server.server_port}"
        print(f"The documentation is available at {url}")
        pdoc.web.open_browser(url)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Build the documentation, or serve it locally.")
    parser.add_argument("--out", "-o", nargs="?", const="tmp/", help="The folder for the HTML files.")
    parser.add_argument("--port", "-p", type=int, default=8080, help="The port of the local server.")
    args = parser.parse_args()

    check_docs_completeness()
    configure_theme()
    if args.out is None:
        serve(args.port)
    else:
        pdoc.pdoc("micro_sam", output_directory=Path(args.out))
        for folder in STATIC_FOLDERS:
            shutil.copytree(folder, Path(args.out) / folder.name, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
