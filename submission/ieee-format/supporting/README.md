# Supporting material for the IEEE-format paper and slides (16 December 2026)

Run from the project root with the project virtual environment. Each script takes an output
directory (the "scratch" directory below) as its argument.

| File | What it produces |
|---|---|
| `sil_full_diag.py` | Truncation diagnostic on all 1,712 Breakfast test videos → `sil_full_diag.json` (Table VII, Fig. 4). Its prefix-history scores reproduce the official seed-0 scores (max. difference 1e-4). |
| `cuts_all.py` | Share of Breakfast training histories ending in SIL, out-of-fold vs in-sample → `cuts_all.json` (Section V-F). |
| `make_figs.py` | Paper SVGs and slide PNGs for the forest plot, demo timeline and truncation chart. Reads the two JSON files from the scratch directory. |
| `make_diagram.py` | Method diagrams (paper Fig. 1 and the slide version). |
| `make_demo_video.py` | The 62-second demo video (`../CV_Demo_230272_230336_230544.mp4`): `.venv/bin/python -B make_demo_video.py OUT.mp4 [POSTER.png]`, run from the project root; needs ffmpeg. `STILLS=2,28,50` renders those seconds as PNGs instead. |
| `build_deck.py` | Fills `SRC_Final_Project_Template.pptx` (restructured: "How to use" removed, one results slide added). |

The paper source is `../paper-source/paper.src.html`; `build.py` numbers citations and prints the PDF with headless Chrome,
the same way the SRC paper was produced.

The A0 poster source is `../poster-source/poster.html`; print it with `google-chrome --headless=new --no-pdf-header-footer --print-to-pdf=poster.pdf poster.html`. Its larger-type charts come from `make_figs.py` with `POSTER_DIR=<folder>` set.
