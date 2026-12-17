"""Fill the CAU SRC template (already restructured into structure.pptx) with the Team Swift content."""
import copy, sys
from pathlib import Path
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Emu

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"

prs = Presentation(HERE / "structure.pptx")
S = list(prs.slides)
src = Presentation(HERE / "structure.pptx")  # untouched copy for cloning card prototypes
LIGHT = copy.deepcopy(next(s for s in list(src.slides)[1].shapes if s.name == "Card: The problem")._element)
DARK = copy.deepcopy(next(s for s in list(src.slides)[2].shapes if s.name == "Card: Research question and objective")._element)
TILE = copy.deepcopy(next(s for s in list(src.slides)[1].shapes if s.name == "Key statistic tile")._element)


def shp(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    sys.exit(f"missing shape {name!r}")


def delete(slide, name):
    """Delete the shape with this exact name, or the single shape whose name starts with it."""
    hits = [x for x in slide.shapes if x.name == name] or [x for x in slide.shapes if x.name.startswith(name)]
    if len(hits) != 1:
        sys.exit(f"delete {name!r}: {len(hits)} matches")
    el = hits[0]._element
    el.getparent().remove(el)


def next_id(slide):
    return max(int(e.get("id")) for e in slide.shapes._spTree.iter(P + "cNvPr")) + 1


def place(el, x, y, w, h):
    off, ext = el.find(".//" + A + "off"), el.find(".//" + A + "ext")
    off.set("x", str(Inches(x))); off.set("y", str(Inches(y)))
    ext.set("cx", str(Inches(w))); ext.set("cy", str(Inches(h)))


def clone(slide, proto, name, x, y, w, h):
    el = copy.deepcopy(proto)
    c = el.find(".//" + P + "cNvPr"); c.set("id", str(next_id(slide))); c.set("name", name)
    place(el, x, y, w, h)
    tree = slide.shapes._spTree
    ext = tree.find(P + "extLst")
    (ext.addprevious(el) if ext is not None else tree.append(el))
    return shp(slide, name)


def move(slide, name, x, y, w, h):
    place(shp(slide, name)._element, x, y, w, h)


# Paragraph specs: (style_index, runs, opts). runs: str or list of (text, bold)
def H(t, **o): return (0, t, o)
def B(t, **o): return (1, t, o)
def B2(t, **o): return (2, t, o)
def L(t, **o): return (1, t, {"bullet": "dot", **o})
def N(t, **o): return (1, t, {"bullet": "num", **o})


def fill(shape, paras, size=None, space_after=None):
    body = shape.text_frame._txBody
    ps = body.findall(A + "p")
    styles = [copy.deepcopy(p) for p in ps] or None
    for p in ps:
        body.remove(p)
    for idx, runs, o in paras:
        p = copy.deepcopy(styles[min(idx, len(styles) - 1)])
        first = p.find(A + "r")
        rpr = copy.deepcopy(first.find(A + "rPr")) if first is not None else etree.Element(A + "rPr")
        for child in list(p):
            if child.tag in (A + "r", A + "br", A + "fld", A + "endParaRPr"):
                p.remove(child)
        ppr = p.find(A + "pPr")
        if ppr is None:
            ppr = etree.SubElement(p, A + "pPr"); p.insert(0, ppr)
        if o.get("bullet"):
            bn = ppr.find(A + "buNone")
            new = [etree.Element(A + "buFont", typeface="Arial")]
            new.append(etree.Element(A + "buChar", char="•") if o["bullet"] == "dot" else etree.Element(A + "buAutoNum", type="arabicPeriod"))
            if bn is not None:
                for e in reversed(new):
                    bn.addnext(e)
                ppr.remove(bn)
            else:
                ppr.extend(new)
            ppr.set("marL", "228600"); ppr.set("indent", "-228600")
        if o.get("align"):
            ppr.set("algn", o["align"])
        if space_after is not None or o.get("after") is not None:
            aft = ppr.find(A + "spcAft")
            if aft is not None:
                aft.find(A + "spcPts").set("val", str(int((o.get("after", space_after)) * 100)))
        if isinstance(runs, str):
            runs = [(runs, None)]
        for text, bold in runs:
            r = etree.SubElement(p, A + "r")
            rp = copy.deepcopy(rpr)
            if bold is not None:
                rp.set("b", "1" if bold else "0")
            sz = o.get("size", size if idx != 0 else None)
            if sz:
                rp.set("sz", str(int(sz * 100)))
            if o.get("color"):
                for f in rp.findall(A + "solidFill"):
                    rp.remove(f)
                sf = etree.Element(A + "solidFill"); etree.SubElement(sf, A + "srgbClr", val=o["color"])
                rp.insert(0, sf)
            r.append(rp)
            etree.SubElement(r, A + "t").text = text
        body.append(p)


def title(slide, text):
    fill(slide.shapes.title, [H(text)])


def picture(slide, path, x, y, w, h, alt):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic._element.find(".//" + P + "cNvPr").set("descr", alt)
    pic.name = "Figure: " + alt[:40]
    return pic


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def guide_to_card(slide, name, paras, proto=LIGHT, size=None, x=8.37, y=2.30, w=4.05, h=4.30):
    delete(slide, next(s.name for s in slide.shapes if s.name.startswith("GUIDE box")))
    card = clone(slide, proto, name, x, y, w, h)
    fill(card, paras, size=size)
    return card


# 1 ── Title ───────────────────────────────────────────────────────────
s = S[0]
fill(s.shapes.title, [H("Learning to Forecast Actions from Imperfect Video Labels: Training on Measured Segmentation Errors", size=36)])
fill(shp(s, "Subtitle 2"), [H("Computer Vision Research Project – Final Presentation"),
                            B("Foziljon Mamadaliev  ·  Hikmatulloh Tohirov  ·  Abdikarim Xalilov  ·  230336 · 230272 · 230544  ·  Team Swift", size=16),
                            B2("Instructor: Ibragim Atadjanov  ·  Fall 2026  ·  December 2026", size=16)])
delete(s, "GUIDE box (delete before presenting)")
notes(s, "About 30 seconds. We are Team Swift. Our question: an action forecaster is trained on perfect action labels but, in use, it reads labels produced by a video segmenter. Does it help to train it on the segmenter's real mistakes instead?")

# 2 ── Introduction ────────────────────────────────────────────────────
s = S[1]
fill(shp(s, "Key statistic tile"), [H("18.1%", size=40), B("Breakfast accuracy from inferred history, vs 60.4% from true history [1]")])
fill(shp(s, "Card: The problem"), [H("The Problem"), B("Action forecasters learn from annotated histories, but in use they read labels from a video segmenter. They never see the errors they will meet.")])
fill(shp(s, "Card: Context and motivation"), [H("Context & Motivation"),
     B("Systems that assist or monitor multi-step tasks such as cooking must predict the next actions from video, where every observed label comes from a segmentation model."),
     B([("Our project: ", True), ("train the same forecaster on the segmenter’s own errors, measured on participants it never saw.", False)])])
guide_to_card(s, "Card: How a forecast is made", [H("How a Forecast Is Made"),
     N("Observe the first 20% or 30% of a video as I3D features"),
     N("MS-TCN labels every observed frame"),
     N("A GRU reads the history as (action, duration) segments"),
     N("It predicts the actions of the next 10–50% of the video")])
notes(s, "About 1.5 minutes. In the original study of this forecaster [1], accuracy on Breakfast falls from 60.4% with true history to 18.1% when the history is inferred from video. The forecaster is trained only on perfect labels, so it never meets the fragmented segments, shifted boundaries and wrong labels that a segmenter produces. Our pipeline has four steps, shown on the right. We keep every step and change only what the forecaster sees during training.")

# 3 ── Research gap ────────────────────────────────────────────────────
s = S[2]
fill(shp(s, "Card: What exists"), [H("What Exists"), B("RNN and CNN forecasters [1] read action labels but train only on annotations. FUTR [2] and ActFusion [3] avoid labels with new feature-based models.")])
fill(shp(s, "Card: The gap"), [H("The Gap"), B("No study trains a label-based forecaster on measured segmenter errors, or tests whether errors on unseen participants matter.")])
fill(shp(s, "Card: Research question and objective"), [H("Research Questions"),
     B([("RQ1  ", True), ("Does training on out-of-fold segmenter histories beat clean-label training?", True)], size=14),
     B([("RQ2  ", True), ("Is the gain specific to errors on unseen participants?", True)], size=14),
     B([("RQ3  ", True), ("What does it cost with clean histories, and what limits accuracy?", True)], size=14)])
guide_to_card(s, "Card: Proposal criteria", [H("Proposal Criteria"),
     B([("Supported ", True), ("if it beats clean-label (B0) and simulated-error (B1) training on predicted histories on both datasets, losing ≤ 1 point with clean histories.", False)]),
     B([("Refuted ", True), ("if B1 or in-sample histories match it, or if the gap between clean and predicted histories is small.", False)])])
notes(s, "About 1 minute. Existing work either trains the label-based forecaster on annotations only [1], or replaces it with new feature-based architectures such as FUTR [2] and ActFusion [3]. Nobody has trained the label-based forecaster on measured segmenter errors. Our three research questions follow, and on the right are the criteria we wrote in the proposal: success means beating both clean-label training and simulated errors on both datasets, at a cost of at most one point with clean input.")

# 4 ── Methods: approach ───────────────────────────────────────────────
s = S[3]
delete(s, "Figure placeholder")
picture(s, FIG / "method_slide.png", 0.92, 2.30, 7.20, 3.30, "Method diagram: out-of-fold segmenters create training histories; shared test pipeline")
fill(shp(s, "Caption and design choice"), [B([("Fig. 1.  ", True), ("Four MS-TCNs, each trained without one participant fold, label every training prefix of that fold.  ", False),
                                              ("Key design choice: ", True), ("every prefix is segmented on its own, exactly as at test time.", False)], size=13)])
guide_to_card(s, "Card: Key design choices", [H("Key Design Choices"),
     L("Same forecaster for every method; only training histories change"),
     L("Predicted history used with probability p, annotations otherwise; targets always annotated"),
     L("Tuning participants held out, including from the segmenters that label their histories"),
     L("5 methods × 9 official splits × 5 seeds")])
notes(s, "About 1.5 minutes. Top row: inside each training split we form four participant-disjoint folds. A segmenter trained on three folds labels every training prefix of the fourth, so every training video gets a history from a segmenter that never saw that person. The forecaster then trains on these histories with probability p, otherwise on annotations; the future targets are always annotations. Bottom row: at test time every method uses the same segmenter and pipeline. The key design choice is that each prefix is segmented on its own, as it would be at test time, so no future frame leaks into a history.")

# 5 ── Methods: data, tools, evaluation ───────────────────────────────
s = S[4]
fill(shp(s, "Card: Data / Participants"), [H("Data / Participants"),
     B("Breakfast: 1,712 videos, 52 participants, 48 actions, 4 splits"),
     B("50Salads: 50 videos, 25 participants, 19 labels, 5 splits"),
     B("Public I3D features and annotations")], size=13)
fill(shp(s, "Card: Tools & Stack"), [H("Tools & Stack"),
     B("Python 3.12, PyTorch 2.5.1"),
     B("MS-TCN and GRU ports checked against the original code (51 tests)"),
     B("One RTX 3050 laptop: 90 segmenters, 279 forecasters")], size=13)
fill(shp(s, "Card: Evaluation Metrics"), [H("Evaluation Metrics"),
     B("Mean-over-classes accuracy (MoC): observe 20% or 30%, predict 10–50%"),
     B("Participant-paired bootstrap, 2,000 draws; 5 seeds")], size=13)
fill(shp(s, "Card: Baseline / Comparison"), [H("Baseline / Comparison"),
     B("B0 clean labels · B1 fitted simulated errors · B2 test-time smoothing · in-sample segmenter histories")], size=13)
guide_to_card(s, "Card: Leakage controls", [H("Leakage Controls"),
     L("Folds split by participant, never by video"),
     L("Tuning fold and its segmenters kept apart from the test"),
     L("Every training and test prefix segmented alone"),
     L("All 3,600 window scores recomputed from saved forecasts")])
notes(s, "About 1 minute. Two standard cooking datasets with official participant splits. We score mean-over-classes accuracy for eight windows: observe 20 or 30 percent, predict 10 to 50 percent. Uncertainty comes from resampling participants, with the same draws for both methods. Four comparators: clean labels, simulated errors fitted to our measured error rate, smoothing at test time, and histories from a segmenter that trained on the same videos. On the right are the safeguards against leakage.")

# 6 ── Results: MVP demonstration ─────────────────────────────────────
s = S[5]
delete(s, "Figure placeholder")
picture(s, FIG / "timeline.png", 0.92, 2.30, 7.20, 2.95, "Timeline: ground truth, MS-TCN history and forecasts for one Breakfast video")
move(s, "Card: What the MVP does", 8.37, 2.30, 4.05, 4.30)
fill(shp(s, "Card: What the MVP does"), [H("What the MVP Does"),
     N("Segments the observed prefix with MS-TCN"),
     N("Forecasts the next 10–50% with the trained GRU"),
     N("Draws truth, history and forecasts on one timeline"),
     B([("Status: ", True), ("working offline on the released features; runs live in about 60 s", False)])])
delete(s, "GUIDE box (delete before presenting)")
live = clone(s, LIGHT, "Card: Live demo", 0.92, 5.40, 7.20, 1.20)
fill(live, [H("Live Demo (60 s): Breakfast video P03_cereals, 20% observed"),
            B("The segmenter labels the whole history as background (SIL), so both forecasts start with SIL instead of pour cereals.", size=13)])
notes(s, "About 1.5 minutes. Live demo, with this figure as the backup. We take the first Breakfast test video in sorted order, so it is not cherry-picked. Top row: the truth; the person is about to pour cereals. Second row: the segmenter's history for the first 20%, which is all background, SIL. Rows three and four: both forecasters continue the background and then predict actions from other recipes. This example previews the main finding on slide 8.")

# 7 ── Results: evaluation findings ───────────────────────────────────
s = S[6]
delete(s, "Figure placeholder")
picture(s, FIG / "forest.png", 0.92, 2.30, 4.30, 4.30, "Paired differences of the proposed method with 95% intervals on both datasets")
fill(shp(s, "Headline number tile 1"), [H("+2.77"), B("MoC points on Breakfast vs clean-label training (95% CI 2.57 to 3.36)", size=13)])
fill(shp(s, "Headline number tile 2"), [H("+1.78"), B("MoC points on 50Salads vs clean-label training (95% CI 0.02 to 3.36)", size=13)])
guide_to_card(s, "Card: What the numbers show", [H("What the Numbers Show"),
     L("3 of 4 primary intervals above zero: criterion not met"),
     L("vs simulated errors: +1.52 on Breakfast, +0.11 on 50Salads (−2.12 to 2.04)"),
     L("In-sample histories beat out-of-fold ones on Breakfast by 0.83"),
     L("Clean histories: no loss; both lower bounds above −1")])
notes(s, "About 1.5 minutes. Each dot is the proposed method minus a comparator, with a 95% interval over participants. Against clean-label training it gains 2.77 points on Breakfast and 1.78 on 50Salads. Against simulated errors it wins on Breakfast but not on 50Salads, so three of our four planned intervals clear zero and the criterion is not met. Surprisingly, on Breakfast the segmenter trained on the same videos did even better. With clean input we lose nothing.")

# 8 ── Results: why Breakfast is hard ─────────────────────────────────
s = S[7]
title(s, "Results: Why Breakfast Is Hard")
delete(s, "Figure placeholder")
picture(s, FIG / "truncation.png", 0.92, 2.30, 4.30, 4.30, "Whole-video vs prefix-only segmentation on 1,712 Breakfast test videos")
fill(shp(s, "Headline number tile 1"), [H("85%"), B("of Breakfast histories end in background (SIL) when the prefix is segmented alone; truth: 5%", size=13)])
fill(shp(s, "Headline number tile 2"), [H("32.7%"), B("B0 with whole-video labels, vs 6.4% with prefix labels (diagnostic: sees future frames)", size=13)])
guide_to_card(s, "Card: What we learned", [H("What We Learned"),
     L("The in-sample segmenter makes the same error: 86% vs 84% of training histories end in SIL"),
     L("So holding participants out changes little; in-sample did best"),
     L("Uniform simulated errors cannot mimic it"),
     L("50Salads is unaffected: 99 of 100 prefixes end in an action")])
notes(s, "About 1 minute. We asked why Breakfast accuracy stays below 10 percent. MS-TCN is trained on whole videos, and Breakfast videos end in background. When we cut a video and segment the prefix alone, the model treats the cut as the end: 85 percent of histories end in SIL, against 5 percent in truth. If the segmenter could see the whole video, a diagnostic only, the clean-label forecaster would jump from 6.4 to 32.7 percent. Because the in-sample segmenter makes this same error, holding participants out changes little, which explains slide 7.")

# 9 ── Discussion ─────────────────────────────────────────────────────
s = S[8]
fill(shp(s, "Text: What the Results Mean"), [B([("RQ1 yes: ", True), ("+2.77 and +1.78 over clean-label training. ", False), ("RQ2 partly: ", True), ("beats simulated errors only on Breakfast, where in-sample is better. ", False), ("RQ3: ", True), ("no clean-input cost; prefix segmentation limits accuracy.", False)], size=13)])
fill(shp(s, "Text: Limitations"), [B("Protocol written after pilots; diagnostic post hoc (seed 0). Five participants per 50Salads split. Simulator missed its frame-error tolerance in 10 of 18 profiles.", size=13)])
fill(shp(s, "Text: Compared with Related Work"), [B("Clean-label baseline within 2.0 points of the published RNN [1] (47.4% vs 49.4%). With predicted histories far below FUTR [2] (9.2% vs 26.6% on Breakfast).", size=13)])
guide_to_card(s, "Card: Status of objectives", [H("Status of Objectives"),
     L("Main comparison, 9 splits × 5 seeds: met"),
     L("Beat B0 and B1 on both datasets: partly (3 of 4)"),
     L("≤ 1-point loss on clean histories: met"),
     L("Refutation checks: partly triggered"),
     L("Weaker segmenter, error types: pilots only")])
notes(s, "About 1 minute. RQ1: yes on both datasets, though 50Salads is weak evidence, with a lower bound of 0.02 from five participants per split. RQ2: only partly; the advantage over simulated errors appears on Breakfast only, and there the in-sample segmenter is even better. RQ3: no cost with clean input; the real limit is how prefixes are segmented. Limitations are on the slide. Our clean-label baseline reproduces the published RNN within two points, while our predicted-history scores are far below FUTR, which reads features directly.")

# 10 ── Conclusion ────────────────────────────────────────────────────
s = S[9]
fill(shp(s, "Column text 1"), [H("Contribution"), B("A leakage-controlled pipeline that trains a forecaster on measured segmenter errors, run on all nine official splits with five seeds.", size=13)])
fill(shp(s, "Column text 2"), [H("Finding"), B("Measured errors beat clean-label training by 2.77 and 1.78 points, but beat simulated errors only on Breakfast.", size=13)])
fill(shp(s, "Column text 3"), [H("Takeaway"), B("On Breakfast, how the prefix is segmented matters more than whose errors the forecaster learns from.", size=13)])
nxt = guide_to_card(s, "Card: Next", [H("Next step"), B("Prefix-aware segmentation", size=24), B2("Train the segmenter on truncated videos, then repeat the comparison: our capstone proposal.", size=16)], proto=DARK)
nxt.text_frame._txBody.find(A + "bodyPr").set("anchor", "ctr")
notes(s, "About 1 minute. Three takeaways. We built and ran a leakage-controlled pipeline on every official split. Training on measured errors beats clean-label training on both datasets, but not simulated errors on 50Salads. And on Breakfast, how the observed prefix is segmented matters more than whose errors the forecaster learns from. That leads to our capstone.")

# 11 ── Capstone: vision ──────────────────────────────────────────────
s = S[10]
fill(shp(s, "Banner: capstone title"), [H("Working capstone title"), B("Prefix-Aware Segmentation for Online Action Anticipation")])
fill(shp(s, "Card: scale-up"), [H("Scale-Up: MVP to Full System"),
     L("Segmenter trained on randomly truncated videos, plus a causal variant"),
     L("All official splits again, five seeds"),
     L("A streaming demo that forecasts while the video plays")])
fill(shp(s, "Card: new contribution"), [H("New Contribution & Outcomes"),
     L("A segmenter built for prefixes, with a simulator matched to its errors"),
     L("Targets: SIL-ending histories below 10% (now 85%); Breakfast MoC from predicted histories ≥ 15% (now 9.2%)")])
guide_to_card(s, "Card: Why a capstone", [H("Why It Is Worth a Capstone"),
     B("Whole-video labels lift B0 from 6.4% to 32.7%, so most of the gap comes from how prefixes are segmented, which we can fix."),
     B("The folds, pipeline and 51 tests are ready to reuse.")])
notes(s, "About 1 minute. Draft capstone, for the team to confirm. The diagnostic shows that most of the Breakfast gap comes from segmenting prefixes. In spring we would train the segmenter on truncated videos, add a causal variant, and rerun the full comparison, with measurable targets on the slide.")

# 12 ── Capstone: plan ────────────────────────────────────────────────
s = S[11]
for i, (month, text) in enumerate([("February", "Prefix-trained and causal segmenters; last-frame accuracy"),
                                   ("March", "Retrain B0, B1 and proposed; all splits, 5 seeds"),
                                   ("April", "Matched simulator; streaming demo"),
                                   ("May", "Analysis, paper and code release")], 1):
    fill(shp(s, f"Phase text {i}"), [H(f"Phase {i} · {month}"), B(text, size=13)])
fill(shp(s, "Card: risks and resources"), [H("Risks & Resources"),
     B("Segmenter reruns need about 84 GPU-hours → reuse folds and features, Kaggle GPU as backup. The fix may not remove the artefact → causal TCN fallback. Needs: GPU laptop, supervision.", size=12)])
guide_to_card(s, "Card: Success criteria", [H("Success Criteria"),
     L("< 10% of prefix histories end in SIL (now 85%)"),
     L("Breakfast MoC from predicted histories ≥ 15% (now 9.2%)"),
     L("Paired intervals vs B0 and a matched B1 above zero on both datasets")])
notes(s, "About 1 minute. Four phases from February to May, each with a deliverable we can check. The main risk is compute; we reuse the existing folds and features and keep Kaggle as a backup. If truncation training does not remove the artefact, we fall back to a causal segmenter.")

# 13 ── Questions & references ────────────────────────────────────────
s = S[12]
fill(shp(s, "Card: references"), [H("References (IEEE style)"),
     B("[1] Y. Abu Farha, A. Richard, and J. Gall, “When will you do what? – Anticipating temporal occurrences of activities,” CVPR, 2018."),
     B("[2] D. Gong et al., “Future transformer for long-term action anticipation,” CVPR, 2022."),
     B("[3] D. Gong, S. Kwak, and M. Cho, “ActFusion: A unified diffusion model for action segmentation and anticipation,” NeurIPS, 2024."),
     B("[5] D. H. Wolpert, “Stacked generalization,” Neural Netw., 1992."),
     B("[6] S. Bengio et al., “Scheduled sampling for sequence prediction with recurrent neural networks,” NeurIPS, 2015."),
     B("[8] Y. Abu Farha and J. Gall, “MS-TCN: Multi-stage temporal convolutional network for action segmentation,” CVPR, 2019.")], size=12, space_after=3)
fill(shp(s, "Card: contact and links"), [H("Contact & Links"),
     B("230336 · 230272 · 230544 @centralasian.uz  ·  paper, code and results package available from Team Swift", size=13)])
guide_to_card(s, "Card: Questions", [H("Thank you", size=32, align="ctr"), B("Questions?", size=16, align="ctr")], proto=TILE)
notes(s, "Q&A. Keep this slide on screen. Reference numbers match the paper.")

prs.save(HERE / "Team_Swift_Presentation.pptx")
print("saved")
