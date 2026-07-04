#!/usr/bin/env python3
import html
import json
import re

DIR = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad/longform"
# blind order from blind_mapping.txt
ORDER = [("A", "fe10"), ("B", "uniform"), ("C", "baseline"), ("D", "wave")]


def inline(s):
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    return s


def convert(text):
    lines = [l.rstrip() for l in text.strip().splitlines()]
    out, title, para = [], None, []

    def flush():
        nonlocal para
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para = []

    for l in lines:
        st = l.strip()
        if not st:
            flush()
            continue
        m = re.match(r"^#{1,3}\s+(.*)$", st)
        b = re.match(r"^\*\*(.+)\*\*$", st)
        if m or b:
            head = (m or b).group(1).strip()
            flush()
            if title is None:
                title = head
            else:
                out.append(f"<h3>{inline(head)}</h3>")
            continue
        para.append(st)
    flush()
    return title or "Untitled", "\n".join(out)


sections, tabs = [], []
for label, arm in ORDER:
    with open(f"{DIR}/{arm}.txt") as f:
        title, body = convert(f.read())
    with open(f"{DIR}/{arm}.json") as f:
        words = len(open(f"{DIR}/{arm}.txt").read().split())
    tabs.append(
        f'<button class="tab" id="tab-{label}" role="tab" aria-controls="story-{label}" '
        f'onclick="show(\'{label}\')"><span class="tab-letter">{label}</span>'
        f'<span class="tab-title">{html.escape(title)}</span>'
        f'<span class="tab-words">{words:,} words</span></button>'
    )
    sections.append(
        f'<section class="story" id="story-{label}" role="tabpanel" hidden>'
        f'<p class="story-eyebrow">Story {label}</p><h2>{inline(title)}</h2>{body}'
        f'<p class="story-end">— end of Story {label} —</p></section>'
    )

page = """<title>Blind reading: four cartographer stories</title>
<style>
  :root {
    --paper: #f2f3ee; --ink: #232a2f; --faint: #5d6a6e;
    --blue: #33628f; --tan: #b5a888; --red: #a03b2e;
  }
  body { background: var(--paper); color: var(--ink);
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    line-height: 1.7; margin: 0; }
  .wrap { max-width: 46rem; margin: 0 auto; padding: 3rem 1.25rem 5rem; }
  header h1 { font-size: 1.9rem; line-height: 1.25; text-wrap: balance; margin: 0 0 0.75rem;
    font-weight: 600; letter-spacing: -0.01em; }
  .protocol { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82rem; line-height: 1.65; color: var(--faint);
    border-top: 1px solid var(--tan); border-bottom: 1px solid var(--tan);
    padding: 0.9rem 0; margin: 1.5rem 0 0; }
  .protocol strong { color: var(--ink); font-weight: 600; }
  .tabs { position: sticky; top: 0; background: var(--paper); z-index: 5;
    display: flex; gap: 0.5rem; padding: 0.9rem 0; margin: 1.2rem 0 2rem;
    border-bottom: 1px solid var(--tan); flex-wrap: wrap; }
  .tab { font-family: inherit; background: none; border: 1px solid var(--tan);
    border-radius: 2px; padding: 0.45rem 0.7rem; cursor: pointer; color: var(--ink);
    display: flex; flex-direction: column; align-items: flex-start; gap: 0.1rem;
    min-width: 9.5rem; flex: 1; text-align: left; }
  .tab:hover { border-color: var(--blue); }
  .tab:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  .tab[aria-selected="true"] { border-color: var(--ink); box-shadow: inset 0 3px 0 var(--red); }
  .tab-letter { font-weight: 700; font-size: 1.05rem; }
  .tab-title { font-style: italic; font-size: 0.82rem; color: var(--faint);
    line-height: 1.3; }
  .tab-words { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.7rem; color: var(--blue); letter-spacing: 0.04em; }
  .story-eyebrow { text-transform: uppercase; letter-spacing: 0.18em;
    font-size: 0.72rem; color: var(--blue);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 2.2rem 0 0.4rem; }
  .story h2 { font-size: 1.55rem; font-weight: 600; margin: 0 0 1.6rem;
    letter-spacing: -0.01em; text-wrap: balance; }
  .story h3 { text-align: center; font-size: 0.95rem; font-weight: 600;
    font-variant-caps: small-caps; letter-spacing: 0.08em; color: var(--faint);
    margin: 2.4rem 0 1.4rem; display: flex; align-items: center; gap: 0.9rem; }
  .story h3::before, .story h3::after { content: ""; flex: 1; height: 1px;
    background: var(--tan); }
  .story p { margin: 0 0 1.05rem; max-width: 65ch; }
  .story > h2 + p::first-letter { initial-letter: 2; -webkit-initial-letter: 2;
    color: var(--red); font-weight: 600; padding-right: 0.35rem; }
  .story-end { text-align: center; color: var(--faint); font-style: italic;
    margin-top: 2.5rem; }
  footer { margin-top: 3.5rem; border-top: 1px solid var(--tan); padding-top: 1.2rem;
    color: var(--faint); font-size: 0.9rem; max-width: 65ch; }
  @media (prefers-reduced-motion: no-preference) {
    .story:not([hidden]) { animation: fade 0.25s ease; }
    @keyframes fade { from { opacity: 0; } to { opacity: 1; } }
  }
</style>
<div class="wrap">
  <header>
    <h1>Four stories, one prompt: a blind reading</h1>
    <div class="protocol">
      <strong>Protocol.</strong> Same model (Gemma&nbsp;4&nbsp;31B), same prompt (a cartographer
      discovers a door that appears on every map she draws but exists in no territory),
      same seed. Only the sampler parameters differ; labels A&ndash;D were shuffled and the
      parameter mapping is withheld until you have ranked the stories.
      All four ended themselves (finish&nbsp;=&nbsp;stop) at roughly the same length.
    </div>
  </header>
  <nav class="tabs" role="tablist" aria-label="Stories">__TABS__</nav>
  __SECTIONS__
  <footer>Read in any order. When you have a ranking (or even a rough better/worse
  split), ask Claude for the reveal.</footer>
</div>
<script>
  function show(label) {
    for (const s of document.querySelectorAll(".story"))
      s.hidden = (s.id !== "story-" + label);
    for (const t of document.querySelectorAll(".tab"))
      t.setAttribute("aria-selected", t.id === "tab-" + label ? "true" : "false");
    window.scrollTo({ top: 0 });
  }
  show("A");
</script>
"""

page = page.replace("__TABS__", "\n".join(tabs)).replace("__SECTIONS__", "\n".join(sections))
out = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad/blind_stories.html"
with open(out, "w") as f:
    f.write(page)
print(out, len(page))
