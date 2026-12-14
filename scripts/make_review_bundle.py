"""Dump an executed notebook as plain text (markdown + code + printed outputs) for review."""
import json, sys

nb = json.load(open(sys.argv[1]))
out = [f"NOTEBOOK: {sys.argv[1]}", "=" * 70, ""]
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "markdown":
        out.append(f"[markdown cell {i}]")
        out.append("".join(c["source"]))
    else:
        out.append(f"[code cell {i}]")
        out.append("".join(c["source"]))
        outs = []
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                outs.append("".join(o["text"]))
            elif o.get("output_type") in ("execute_result", "display_data"):
                t = o.get("data", {}).get("text/plain")
                if t:
                    outs.append("".join(t))
                elif "image/png" in o.get("data", {}):
                    outs.append("<figure: matplotlib plot>")
            elif o.get("output_type") == "error":
                outs.append("ERROR: " + o.get("ename", "") + ": " + o.get("evalue", ""))
        if outs:
            out.append("OUTPUT:")
            out.append("\n".join(outs))
    out.append("")
text = "\n".join(out)
open(sys.argv[2], "w").write(text)
print(sys.argv[2], len(text), "chars")
