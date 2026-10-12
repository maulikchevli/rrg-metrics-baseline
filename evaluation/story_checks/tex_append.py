"""Insert (or refresh) the story-check frames at the end of combine_out/tables.tex, between marker comments.

    python3 evaluation/story_checks/tex_append.py [tables.tex]

Idempotent: everything between the markers is replaced by the current <exp>/frame.tex files (A0..C2 order).
Frames go after every existing frame, so main_figure/figdata.py (first tabular after its frame titles) is unaffected.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "tables.tex"
BEGIN, END = "% ==== story_checks:begin ====", "% ==== story_checks:end ===="
ORDER = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "B1", "B2", "B3", "C1", "C2", "C3"]


def main():
    frames = []
    for e in ORDER:
        for f in sorted((HERE).glob(f"{e}_*/frame*.tex")):
            frames.append(f"% ---- {f.parent.name}/{f.name}\n" + f.read_text().strip() + "\n")
    t = TEX.read_text()
    if BEGIN in t:
        t = t[:t.index(BEGIN)] + t[t.index(END) + len(END):].lstrip("\n")
    if not frames:
        TEX.write_text(t)
        return
    sep = (r"\begin{frame}[plain]" "\n" r"\vfill" "\n" r"\begin{center}" "\n"
           r"{\color{accent}\Large\textbf{Evaluation checks}}\par\vspace{6pt}" "\n"
           r"{\color{muted}\small chance floors, collapse, linked sizes, injected errors (combine\_out/ci/story\_checks)}"
           "\n" r"\end{center}" "\n" r"\vfill" "\n" r"\end{frame}" "\n")
    block = f"{BEGIN}\n{sep}\n" + "\n".join(frames) + f"{END}\n"
    i = t.rindex(r"\end{document}")
    TEX.write_text(t[:i] + block + "\n" + t[i:])
    print(f"{len(frames)} story frame(s) -> {TEX}")


if __name__ == "__main__":
    main()
