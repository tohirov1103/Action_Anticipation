"""Build paper.html from paper.src.html: fill measured values, number citations by first appearance, print to PDF."""
import json, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE.parent / "supporting"  # holds cuts_all.json
REFS = {
    "abufarha2018": "Y. Abu Farha, A. Richard, and J. Gall, “When will you do what? – Anticipating temporal occurrences of activities,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2018, pp. 5343–5352.",
    "futr": "D. Gong, J. Lee, M. Kim, S. J. Ha, and M. Cho, “Future transformer for long-term action anticipation,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2022, pp. 3052–3061.",
    "actfusion": "D. Gong, S. Kwak, and M. Cho, “ActFusion: A unified diffusion model for action segmentation and anticipation,” in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, 2024, arXiv:2412.04353.",
    "mmant": "S. Kim, G. Kaviani, M. Prabhushankar, and G. AlRegib, “Multi-level and multi-modal action anticipation,” in <i>Proc. IEEE Int. Conf. Image Process. (ICIP)</i>, 2025, arXiv:2506.02382.",
    "wolpert": "D. H. Wolpert, “Stacked generalization,” <i>Neural Netw.</i>, vol. 5, no. 2, pp. 241–259, 1992, doi: 10.1016/S0893-6080(05)80023-1.",
    "bengio": "S. Bengio, O. Vinyals, N. Jaitly, and N. Shazeer, “Scheduled sampling for sequence prediction with recurrent neural networks,” in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, 2015, pp. 1171–1179.",
    "uaa": "Y. Abu Farha and J. Gall, “Uncertainty-aware anticipation of activities,” in <i>Proc. IEEE/CVF Int. Conf. Comput. Vis. Workshops (ICCVW)</i>, 2019, arXiv:1908.09540.",
    "mstcn": "Y. Abu Farha and J. Gall, “MS-TCN: Multi-stage temporal convolutional network for action segmentation,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2019, arXiv:1903.01945.",
    "i3d": "J. Carreira and A. Zisserman, “Quo vadis, action recognition? A new model and the Kinetics dataset,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2017.",
    "zenodo": "Y. Abu Farha, “Pre-computed features used for evaluating MS-TCN,” Zenodo, 2020, doi: 10.5281/zenodo.3625992.",
    "kingma": "D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2015.",
    "gru": "K. Cho <i>et al.</i>, “Learning phrase representations using RNN encoder–decoder for statistical machine translation,” in <i>Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)</i>, 2014, pp. 1724–1734.",
    "kuehne": "H. Kuehne, A. Arslan, and T. Serre, “The language of actions: Recovering the syntax and semantics of goal-directed human activities,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2014.",
    "stein": "S. Stein and S. J. McKenna, “Combining embedded accelerometers with computer vision for recognizing food preparation activities,” in <i>Proc. ACM Int. Joint Conf. Pervasive Ubiquitous Comput. (UbiComp)</i>, 2013.",
    "efron": "B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. New York, NY, USA: Chapman &amp; Hall, 1993.",
    "cameron": "A. C. Cameron, J. B. Gelbach, and D. L. Miller, “Bootstrap-based improvements for inference with clustered errors,” <i>Rev. Econ. Stat.</i>, vol. 90, no. 3, pp. 414–427, 2008.",
}

src = (HERE / "paper.src.html").read_text()

cuts = json.loads((S / "cuts_all.json").read_text())
n = sum(x["cuts"] for x in cuts.values())
pct = lambda k, f: f"{100 * sum(x[k][f] for x in cuts.values()) / n:.1f}"
values = {"CUTS_N": f"{n:,}", "OOF_SIL": pct("oof_cuts", "sil"), "INS_SIL": pct("in_sample_cuts", "sil"),
          "GT_SIL": f"{100 * sum(x['gt_sil'] for x in cuts.values()) / n:.1f}",
          "OOF_OK": pct("oof_cuts", "last_ok"), "INS_OK": pct("in_sample_cuts", "last_ok")}
for k, v in values.items():
    src = src.replace("{{" + k + "}}", v)

order = []
def number(match):
    keys = [k.strip().lstrip("@") for k in match.group(1).split(";")]
    nums = []
    for k in keys:
        if k not in REFS:
            sys.exit(f"unknown citation {k}")
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    nums = sorted(set(nums))
    runs, start = [], nums[0]
    for a, b in zip(nums, nums[1:] + [None]):
        if b != a + 1:
            runs.append(f"[{start}]" if start == a else (f"[{start}], [{a}]" if a == start + 1 else f"[{start}]–[{a}]"))
            start = b
    return ", ".join(runs)

body = re.sub(r"\[(@[\w]+(?:\s*;\s*@[\w]+)*)\]", number, src)
unused = set(REFS) - set(order)
if unused:
    sys.exit(f"unused references {unused}")
refs = "\n".join(f'<div class="ref"><span>[{i}]</span><span>{REFS[k]}</span></div>' for i, k in enumerate(order, 1))
body = body.replace("{{REFERENCES}}", refs)
left = re.findall(r"\{\{\w+\}\}|\[@", body)
if left:
    sys.exit(f"unfilled placeholders {left}")
(HERE / "paper.html").write_text(body)
print(values, f"{len(order)} references")

pdf = HERE / "paper.pdf"
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (HERE / "paper.html").as_uri()], check=True, capture_output=True)
print(subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout.split("Pages:")[1].split("\n")[0].strip(), "pages")
