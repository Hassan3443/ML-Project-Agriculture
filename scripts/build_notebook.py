"""Turn a '# %%' delimited .py source file into a Jupyter notebook."""
import io
import json
import sys
import pathlib
import tokenize

def strip_comments(code):
    """Remove every # comment from a code cell, leaving strings untouched."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return "\n".join(l for l in code.splitlines() if not l.strip().startswith("#"))
    out = []
    for tok in toks:
        if tok.type == tokenize.COMMENT:
            continue
        out.append(tok)
    try:
        return tokenize.untokenize(out).strip("\n")
    except Exception:
        return "\n".join(l for l in code.splitlines() if not l.strip().startswith("#"))


def build(src, dst):
    text = pathlib.Path(src).read_text()
    cells, cur, kind = [], [], "code"
    def flush():
        nonlocal cur, kind
        if cur:
            body = "\n".join(cur).strip("\n")
            if body.strip():
                if kind == "markdown":
                    cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(True)})
                else:
                    body = strip_comments(body)
                    if body.strip():
                        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                                      "outputs": [], "source": body.splitlines(True)})
        cur = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            continue
        cur.append(line)
    flush()
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10"}},
          "nbformat": 4, "nbformat_minor": 5}
    pathlib.Path(dst).write_text(json.dumps(nb, indent=1))
    print(f"wrote {dst}: {len(cells)} cells")

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
