"""c/tui_mascot.h from c/tools/mascot_poses.json: 19 poses, 20 x 20 pixels each, for the terminal's bird.
(The chat page no longer shows the bird; its pose data moved here from ui/index.html.) Run it when the poses change:

    python3 c/tools/make_tui_mascot.py
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
poses = json.loads((ROOT / "c" / "tools" / "mascot_poses.json").read_text(encoding="utf-8"))
assert all(len(p) == 20 and all(len(r) == 20 for r in p) for p in poses.values()), "a pose is not 20 x 20"
out = ["/* The terminal mascot (c/tools/mascot_poses.json), its poses as they are: 20 x 20 pixels.",
       "   Written by tools/make_tui_mascot.py; do not edit by hand. A letter is a colour (MPAL in",
       "   tui.c), '.' is empty. */",
       "enum { " + ", ".join("P_" + n.upper() for n in poses) + ", P_COUNT };",
       "static const char *const POSES[P_COUNT][20] = {"]
for name, rows in poses.items():
    out.append("    { /* %s */" % name)
    out += ['        "%s",' % r for r in rows]
    out.append("    },")
out.append("};")
(ROOT / "c" / "tui_mascot.h").write_text("\n".join(out) + "\n", encoding="utf-8")
print("c/tui_mascot.h:", len(poses), "poses")
