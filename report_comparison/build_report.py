"""Assembles Helmet_Detection_Model_Comparison_Report.pdf from data/ and figures/."""
import json
from pathlib import Path
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor as H, white
from reportlab.lib.styles import ParagraphStyle as PS
from reportlab.pdfbase import pdfmetrics; from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import *
A = Path(__file__).resolve().parent; J = lambda n: json.load(open(A / "data" / n))
for n, f in (("C", "calibri"), ("CB", "calibrib"), ("CI", "calibrii"), ("CZ", "calibriz")): pdfmetrics.registerFont(TTFont(n, f"C:/Windows/Fonts/{f}.ttf"))
pdfmetrics.registerFontFamily("C", normal="C", bold="CB", italic="CI", boldItalic="CZ")
INK, SUB = H("#191919"), H("#5c5c5c"); W = A4[0] - 4 * cm - 12
b = PS("b", fontName="C", fontSize=10.5, leading=14.6, textColor=INK, spaceAfter=7)
h1 = PS("h1", b, fontName="CB", fontSize=15, leading=19, spaceBefore=12, spaceAfter=6, keepWithNext=1); h2 = PS("h2", b, fontName="CB", fontSize=11.5, leading=15, spaceBefore=6, spaceAfter=3, keepWithNext=1)
cap = PS("cap", b, fontSize=9, leading=11.6, textColor=SUB, spaceBefore=3, spaceAfter=11); tc = PS("tc", b, fontSize=9.3, leading=11.8, spaceAfter=0); th = PS("th", tc, fontName="CB"); bl = PS("bl", b, leftIndent=12, bulletIndent=1, spaceAfter=4)
s = []; P = lambda t, st=b: s.append(Paragraph(t, st)); B = lambda t: s.append(Paragraph(t, bl, bulletText="•"))
def pic(n, w=W): x, y = PI.open(A / "figures" / n).size; return Image(str(A / "figures" / n), w, w * y / x)
def fig(n, c): s.append(KeepTogether([pic(n), Paragraph(c, cap)]))
def table(rows, ws, c, hi=()):
    t = Table([[Paragraph(str(v), th if r == 0 else tc) for v in q] for r, q in enumerate(rows)], [W * w for w in ws], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, INK), ("LINEBELOW", (0, 0), (-1, 0), .6, INK), ("LINEBELOW", (0, 1), (-1, -1), .3, H("#dddddd")), ("LINEBELOW", (0, -1), (-1, -1), 1, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 4)] + [("BACKGROUND", (0, r), (-1, r), H("#eef4fc")) for r in hi]))
    q = [Paragraph(c, PS("ct", cap, spaceBefore=4, spaceAfter=4)), t, Spacer(1, 10)]; s.append(KeepTogether(q) if len(rows) < 12 else q[0]); 
    if len(rows) >= 12: s.extend(q[1:])
R, Y = J("slices_rcnn.json"), J("slices_yolo.json"); T = J("latency.json"); rr, ry = J("robust_rcnn.json"), J("robust_yolo.json"); vr, vy = J("video_rcnn.json")["res"]["0.5"], J("video_yolo.json")["res"]["0.5"]
def pr(S, k, c):
    M = S["sweep"][k]; p = M[c][c] / sum(M[i][c] for i in range(3)); r = M[c][c] / sum(M[c]); return 100 * p, 100 * r, 200 * p * r / (p + r)
f1 = lambda v: f"{v:.1f}"; best = lambda x, y, d=1: (f"<b>{x:.{d}f}</b>", f"{y:.{d}f}") if round(x, d) > round(y, d) else (f"{x:.{d}f}", f"<b>{y:.{d}f}</b>") if y > x else (f"{x:.{d}f}",) * 2

P("Faster R-CNN and YOLOv8 for Safety-Helmet Detection", PS("t", h1, fontSize=22, leading=26, spaceBefore=0, spaceAfter=2)); P("A comparative analysis from our own training and testing, with guidance on which model to use where · December 2026", PS("st", b, textColor=SUB, spaceAfter=10))
box = [Paragraph("Summary", h2), Paragraph("We trained Faster R-CNN (ResNet-50 FPN) and YOLOv8 Nano on the same 5,457 images and tested both on the same 1,517 images, using one evaluator and one laptop GPU (RTX 5050).", b),
 Paragraph("<b>Faster R-CNN is the more accurate model, and the gap is widest where safety depends on it.</b> Across the whole test set the two look close (AP50 92.3% against 90.7%). On worksite photos, at the usual 0.5 confidence setting, Faster R-CNN finds 71% of people without a helmet and YOLOv8n finds 46%.", b),
 Paragraph("<b>YOLOv8n is the only one of the two that keeps up with live video.</b> It processes 720p video at 62 frames per second against 12, and still manages 24 on a CPU, where Faster R-CNN needs 1.6 seconds per image.", b),
 Paragraph("<b>Recommendation:</b> Faster R-CNN for photos, audits and evidence; YOLOv8n for webcams, CCTV and devices without a GPU. For a complete system, let YOLOv8n watch the stream and Faster R-CNN check selected frames.", PS("x", b, spaceAfter=2))]
t = Table([[box]], [W]); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), H("#eef4fc")), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)])); s.append(t); s.append(Spacer(1, 6))

P("1. What was compared", h1); P("The task", h2)
P("Given a photo or video frame, the detector draws a box around every head and labels it <b>hat</b> (wearing a helmet) or <b>person</b> (not wearing one). The second name is misleading: the boxes surround the bare head, not the whole body. This report therefore says “bare head”. It is the class that raises a safety alarm.")
P("The two models", h2)
P("<b>Faster R-CNN</b> [1] works in two stages: it first proposes regions that may contain an object, then examines each one to classify it and refine its box. <b>YOLOv8</b> [2] predicts all boxes and classes in a single pass. We used the Nano version, the smallest in its family. Both started from weights pre-trained on the COCO dataset [3].")
table([["", "Faster R-CNN", "YOLOv8n"], ["Design", "Two-stage, ResNet-50 FPN backbone", "One-stage, anchor-free"], ["Parameters", f"{T['rcnn']['params']/1e6:.1f} million", f"{T['yolo']['params']/1e6:.1f} million"], ["Weights file", "165.8 MB", "6.5 MB"], ["Input size", "Short side 800 px, long side up to 1,333 px", "Long side 640 px"], ["Training", "5 epochs, batch 4, SGD, learning rate 0.005 then 0.0005", "15 epochs, batch 16, AdamW, learning rate about 0.0017, falling linearly"], ["Augmentation", "Flip, brightness, contrast, blur", "Mosaic, flip, scale, shift, colour"], ["Training time", "About 12 hours", "About 40 minutes"]], (.18, .42, .40), "<b>Table 1.</b> The two models as trained. The Faster R-CNN time is estimated from file timestamps; the YOLOv8n time comes from its training log.")
P("The data", h2)
P("The 7,581 images match the public Safety Helmet Wearing Dataset [4] in size and label counts. They are split into 5,457 for training, 607 for validation and 1,517 for testing. The images come from two very different sources, worksite pictures and classroom footage [5], and this matters for every result that follows.")
c = R["counts"]
table([["Test images", "Images", "Helmets", "Bare heads"], ["Worksite photos (site, news and stock pictures)", *[f"{v:,}" for v in c["site"]]], ["Classroom CCTV (lecture halls)", *[f"{v:,}" for v in c["class"]]], ["Total", *[f"{v:,}" for v in c["all"]]]], (.52, .16, .16, .16), "<b>Table 2.</b> What the test set contains. Only 343 of its 22,558 bare heads (1.5%) appear in worksite photos.")
g = (W - 8) / 2; s.append(KeepTogether([Table([[pic("dom_site.jpg", g), pic("dom_class.jpg", g)]], [g + 8, g], style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]), Paragraph("<b>Figure 1.</b> A worksite photo (left) and a classroom frame (right) with their correct labels: green for helmet, red for bare head. Both models label all nine heads in the left photo correctly.", cap)]))
P("An overall “person” score therefore mostly measures how well a model finds students in a lecture hall. We report worksite photos separately, because that is where the system would be used. The report follows the general approach of Ahmed and Das [6], who compared the same two model families on traffic scenes, and adds measured speed, image-quality tests and results by scene type.")

P("2. Training", h1)
P("Both models learned steadily, with no sign of overfitting. Neither had fully levelled off: Faster R-CNN’s validation loss was still falling slightly at epoch 5, and YOLOv8n reached its best validation score in its final epoch. Both would probably gain a little from longer training.")
fig("training.png", "<b>Figure 2.</b> Training history. The panels use different measures because the two training scripts recorded different things, so compare the shapes and not the heights.")

P("3. Accuracy", h1)
P("<b>AP50</b> summarises how well a model finds objects without raising false alarms, counting a box as correct if it overlaps the true box by at least 50%. <b>mAP 50–95</b> averages the same score over stricter overlaps, so it also rewards tight boxes. <b>Recall</b> is the share of real heads found. <b>Precision</b> is the share of detections that are right.")
rows = [["Measure (%)", "Faster R-CNN", "YOLOv8n", "Gap, points (95% interval)"]]
for n, k, m, ci in (("All images: AP50", "all", "ap50", "0.9 to 2.5"), ("All images: AP75", "all", "ap75", "1.5 to 3.5"), ("All images: mAP 50–95", "all", "map", "0.6 to 1.8"), ("Worksite: AP50", "site", "ap50", "6.0 to 10.8"), ("Worksite: mAP 50–95", "site", "map", "2.6 to 5.7"), ("Worksite: helmet mAP 50–95", "site", "hat", "0.3 to 2.7"), ("Worksite: bare-head mAP 50–95", "site", "person", "3.9 to 10.0")):
    x, y = R[k][m], Y[k][m]; rows.append([n, *best(x, y), f"{x-y:+.1f} ({ci})"])
table(rows, (.38, .18, .16, .28), "<b>Table 3.</b> Accuracy on the test set. The intervals come from resampling the test images; none of them includes zero.", (4, 5, 6, 7))
fig("domain.png", "<b>Figure 3.</b> The models are close overall, on helmets and in classrooms. They separate on bare heads in worksite photos.")
P("What happens at a working setting", h2)
P("In use, a detector reports only boxes above a chosen confidence. Our test and webcam scripts use 0.5. Table 4 shows what that means on worksite photos.")
rows = [["Worksite photos, confidence 0.5", "Faster R-CNN", "YOLOv8n"]]
for n, cl, q in (("Bare heads found (recall)", 2, 1), ("Bare-head alarms that are right (precision)", 2, 0), ("Helmets found (recall)", 1, 1), ("Helmet detections that are right (precision)", 1, 0)):
    x, y = pr(R, "site@0.5", cl)[q], pr(Y, "site@0.5", cl)[q]; rows.append([n, *[v + "%" if not v.endswith("</b>") else v[:-4] + "%</b>" for v in best(x, y)]])
rows.append(["Bare heads wrongly labelled as helmets", f"{R['sweep']['site@0.5'][2][1]} of 343", f"<b>{Y['sweep']['site@0.5'][2][1]}</b> of 343"])
table(rows, (.52, .24, .24), "<b>Table 4.</b> Results at the default setting. YOLOv8n is more cautious: it raises fewer false alarms and misses more people.")
P("The confidence setting explains part of this gap but not all of it. When both are tuned to about 75% precision on bare heads, Faster R-CNN (at 0.6) finds 70% and YOLOv8n (at 0.25) finds 57%. In Figure 4 the Faster R-CNN curve lies to the right of the YOLOv8n curve for both classes, so for the same false-alarm rate it finds more heads.")
fig("operating.png", "<b>Figure 4.</b> The trade-off between finding heads and avoiding false alarms as the confidence setting changes. Dots mark 0.5. Higher and further right is better.")
B("<b>YOLOv8n should not run at 0.5 in this project.</b> Lowering it to 0.25 raises bare-head recall on worksite photos from 46% to 57%, and three in four alarms are still right."); B("<b>Faster R-CNN can run higher.</b> At 0.7 its bare-head precision rises from 70% to 80%, and recall slips only from 71% to 69%.")

P("4. Where the difference comes from", h1); P("Small and distant heads", h2)
P("Head size is the strongest factor. For large heads the models are close, and YOLOv8n’s boxes on large helmets are marginally tighter. As heads shrink, YOLOv8n falls away faster. One likely reason is input size: Faster R-CNN sees a larger version of each photo, so a distant head keeps more detail.")
fig("size.png", "<b>Figure 5.</b> AP50 on worksite photos by head size, both classes averaged. Below 10 px both models are weak, but Faster R-CNN is nearly three times better.")
P("Crowds", h2)
P(f"In images with more than 50 heads, AP50 is {R['crowd 51+']['ap50']:.0f}% for Faster R-CNN and {Y['crowd 51+']['ap50']:.0f}% for YOLOv8n. As configured in our scripts, Faster R-CNN returns at most 100 boxes per image, so very large crowds need that limit raised. These tests used 300 for both.")
P("Poor image quality", h2)
P("We degraded 200 worksite photos in five ways to imitate common camera problems. These are simulations, not real night or fog footage. Faster R-CNN stays ahead in four of the five. Under heavy compression, as on a poor network link, YOLOv8n is slightly ahead on AP50.")
fig("robust.png", "<b>Figure 6.</b> AP50 on the same 200 worksite photos under simulated camera problems.")
q = lambda d, k: 100 * d[k]["cm"][2][2] / sum(d[k]["cm"][2])
P(f"Darkness hurts both models badly at the 0.5 setting. Bare-head recall falls from {q(rr,'clean'):.0f}% to {q(rr,'dark'):.0f}% for Faster R-CNN and from {q(ry,'clean'):.0f}% to {q(ry,'dark'):.0f}% for YOLOv8n. Neither model should be relied on at night without better lighting or night-time training images.")

P("5. Speed", h1)
P("Each time runs from a decoded image to finished boxes, one image at a time, on the RTX 5050 Laptop GPU and the Core i7-13620H CPU. The video figure also includes reading the file and drawing the boxes.")
fig("speed.png", "<b>Figure 7.</b> Frames per second. The dotted line is a standard 30 FPS camera.")
L = lambda k: T[k]["gpu"]
table([["", "Faster R-CNN", "YOLOv8n"], ["Time per photo, GPU", f"{L('rcnn')['repeat_mean']:.0f} ms", f"<b>{L('yolo')['repeat_mean']:.0f} ms</b>"], ["720p video, end to end", f"{T['rcnn']['video720_fps']:.0f} FPS", f"<b>{T['yolo']['video720_fps']:.0f} FPS</b>"], ["Time per photo, CPU only", f"{T['rcnn']['cpu']['mean']/1000:.1f} s", f"<b>{T['yolo']['cpu']['mean']:.0f} ms</b>"], ["Peak GPU memory", f"{T['rcnn']['vram_mb']:.0f} MB", f"<b>{T['yolo']['vram_mb']:.0f} MB</b>"], ["Time to process 1 hour of 30 FPS video", "about 2.5 hours", "<b>about 30 minutes</b>"]], (.44, .28, .28), "<b>Table 5.</b> Speed and memory. The last row is calculated from the measured video speed.")
P("At 12 FPS, Faster R-CNN can examine about two of every five frames from a 30 FPS camera. For slow-moving scenes that may be enough, but the display will look jerky and there is no spare capacity for a second camera.")

P("6. Examples from the test set", h1)
P("All four photos are worksite test images with no near-copy in the training data, shown at 0.5 confidence. Green means the model said “helmet”; red means it said “bare head”. They were chosen to illustrate specific behaviours, not as a random sample.")
for n, c in (("cap", "<b>Figure 8. A cap is not a helmet.</b> Faster R-CNN flags the man in the green cap as unprotected. YOLOv8n finds both helmets but reports nothing for him, so no alarm would be raised."), ("flip", "<b>Figure 9. The most dangerous error.</b> The taller man has no helmet. Faster R-CNN says so; YOLOv8n labels him as wearing one. The photo cuts off the top of his head, which makes the case harder. This error is not unique to YOLOv8n: across all worksite photos Faster R-CNN made it 31 times and YOLOv8n 22 times."), ("far", "<b>Figure 10. A wide view from a high camera.</b> Faster R-CNN picks out many of the tiny helmets. YOLOv8n reports none."), ("glove", "<b>Figure 11. YOLOv8n does better.</b> Faster R-CNN mistakes a yellow glove for a helmet and gives the one real head conflicting labels. YOLOv8n returns a single correct box.")):
    s.append(KeepTogether([Table([[Paragraph("Faster R-CNN", th), Paragraph("YOLOv8n", th)], [pic(f"{n}_rcnn.jpg", g), pic(f"{n}_yolo.jpg", g)]], [g + 8, g], style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, 0), 3), ("TOPPADDING", (0, 0), (-1, -1), 0)]), Paragraph(c, cap)]))

P("7. Which model to use in each situation", h1)
seen = lambda v: 100 * v["seen"] / v["tot"]
table([["Situation", "Use", "Why"],
 ["Single photos, inspections, audits", "<b>Faster R-CNN</b>", "Finds 71% of bare heads against 46%. A 70 ms wait does not matter for a photo."],
 ["Large photo archives", "<b>Faster R-CNN</b>", "10,000 photos take about 12 minutes of detection time, against 2. Accuracy is worth the wait."],
 ["Recorded video, accuracy first", "<b>Faster R-CNN</b>, on every 5th frame", "One hour of footage then takes about 30 minutes. People rarely change helmets within a fifth of a second."],
 ["Recorded video, every frame", "<b>YOLOv8n</b>", "About 30 minutes per hour of footage, against 2.5 hours."],
 ["Live webcam or CCTV", "<b>YOLOv8n</b> at 0.25 confidence", "62 FPS end to end. Faster R-CNN reaches 12 and drops more than half the frames."],
 ["Several cameras on one GPU", "<b>YOLOv8n</b>", "Capacity for about two streams at 30 FPS, or six at 10 FPS (calculated, not tested)."],
 ["Laptop or edge device without a GPU", "<b>YOLOv8n</b>", "24 FPS on our laptop CPU against 0.6. A smaller edge device will be slower."],
 ["Distant workers, high or wide cameras", "<b>Faster R-CNN</b>", "35% AP50 against 13% on heads under 10 px. Moving or zooming the camera helps more than either model."],
 ["Dense crowds", "<b>Faster R-CNN</b>", "75% AP50 against 71% above 50 heads. Raise the 100-box limit."],
 ["Low light, blur, haze", "<b>Faster R-CNN</b>, with care", "Ahead in simulations, but both lose a lot of accuracy."],
 ["Heavily compressed video", "<b>YOLOv8n</b>", "Slightly better AP50 (62% against 59%) and much faster."],
 ["Close-up check, such as a gate camera", "<b>YOLOv8n</b> for helmets", "On helmets over 40 px the two are level (98% AP50 each). Faster R-CNN still leads on large bare heads, 91% to 81%."]], (.27, .24, .49), "<b>Table 6.</b> Recommendations by situation, based on the measurements in this report.")
P("How the models behave on moving video", h2)
P(f"We had no labelled video, so we made 14 short clips by moving a virtual 720p camera across worksite test photos and adding noise and compression. Counting every visible head in every frame, Faster R-CNN found {seen(vr):.0f}% and YOLOv8n {seen(vy):.0f}% at 0.5 confidence. Detections were steady for both: a head switched between found and missed in about 2% of frame-to-frame steps. The sample is small and simulated, so treat it as indicative.")
P("Recommended design: use both", h2)
P("The two models suit different halves of the same job. YOLOv8n can watch the live stream at a low confidence setting, so that it misses less. When it sees a possible bare head, and also at a fixed interval such as once per second, the frame goes to Faster R-CNN for a second opinion before an alarm is recorded. Each check costs about 70 ms and can run in the background. The fixed interval matters because YOLOv8n cannot pass on people it never noticed. We have not yet built or tested this combination.")

P("8. Limitations", h1)
B("<b>Few bare heads on worksites.</b> The key comparison rests on 343 examples. The direction is clear, but the exact size of the gap is less certain."); B("<b>Some test images resemble training images.</b> By image fingerprint, 430 of the 1,517 test images (28%) have a near-copy in the training or validation data, mostly classroom frames taken moments apart. Removing them hardly changes the worksite result: AP50 is 84.8% against 76.5%."); B("<b>Not a contest between model families.</b> We compared a large two-stage model at high input resolution with the smallest YOLOv8 at 640 px, trained for different numbers of epochs. A larger YOLOv8 at higher resolution could narrow the gap."); B("<b>Confidence settings were compared on the test set.</b> The values suggested here should be confirmed on validation images before deployment."); B("<b>One computer, one image at a time.</b> Speeds will differ on other hardware or with optimised runtimes. No live camera was tested.")
P("Next steps", h2)
P("In order of expected value: collect and label more worksite images of people without helmets, including caps, hoods and night scenes; train YOLOv8s or YOLOv8n at 960–1,280 px to improve distant heads; rebuild the split so that frames from one camera session stay together; then build and test the combined system on real site video.")
P("9. Conclusion", h1)
P("Faster R-CNN is the better detector and YOLOv8n is the better real-time component. The overall scores suggest a near tie, but they are dominated by classroom footage. On worksite photos Faster R-CNN misses far fewer people without helmets, while YOLOv8n runs about five times faster on video and is usable without a GPU. Use Faster R-CNN when a person will act on the result later, YOLOv8n when the answer is needed now, and both together where the site can support it.")

P("Appendix: how the results were measured", h1)
P("Both models’ detections were scored with the same COCO evaluator (pycocotools), allowing up to 300 boxes per image. Confidence cut-offs were 0.001 for accuracy scores and 0.5 where stated. Intervals use 120 paired resamples of all test images and 200 of the worksite images. GPU timing used 100 worksite photos after warm-up, and a repeat run on 720p frames agreed. CPU timing used 12 photos. The simulated conditions were: long side reduced to 320 px, 60% haze, horizontal motion blur, darkening with noise, and JPEG quality 10.")
table([["Earlier project figure", "This report", "Reason for the change"], ["YOLOv8n AP50 91.3%, mAP 58.1%", "90.7%, 58.0%", "Earlier scores came from two different evaluators; both models now share one."], ["Faster R-CNN AP50 91.8%, mAP 58.7%", "92.3%, 59.0%", "Up to 300 boxes per image instead of 100. With the old settings we reproduce 91.8%."], ["Faster R-CNN 22–28 FPS", "14 FPS (photos)", "Earlier value was an estimate; this one is measured."], ["YOLOv8n about 120 FPS", "86 FPS (photos), 62 FPS (video)", "Measured, including image preparation and box output."], ["YOLOv8n training about 25 minutes", "About 40 minutes", "Taken from the training log, including the resumed run."]], (.33, .25, .42), "<b>Table 7.</b> Changes from figures quoted earlier in this project.")
P("References", h1)
for i, r in enumerate(("S. Ren, K. He, R. Girshick and J. Sun, “Faster R-CNN: Towards real-time object detection with region proposal networks,” NeurIPS, 2015.", "G. Jocher, A. Chaurasia and J. Qiu, “Ultralytics YOLOv8,” 2023. github.com/ultralytics/ultralytics", "T.-Y. Lin et al., “Microsoft COCO: Common objects in context,” ECCV, 2014.", "Safety Helmet Wearing Dataset (SHWD). github.com/njvisionpower/Safety-Helmet-Wearing-Dataset", "D. Peng et al., “Detecting heads using feature refine net and cascaded multi-scale architecture,” ICPR, 2018 (SCUT-HEAD, the classroom images).", "I. Ahmed and R. Das, “Comparative analysis of YOLO and Faster R-CNN models for detecting traffic object,” IJACSA, vol. 16, no. 3, 2025."), 1): P(f"[{i}] {r}", PS("r", b, fontSize=9.3, leading=12, leftIndent=18, firstLineIndent=-18, spaceAfter=3))
def foot(c, d): c.setFont("C", 9); c.setFillColor(SUB); c.drawString(2 * cm, 1.2 * cm, "Safety-helmet detection: Faster R-CNN and YOLOv8"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))
SimpleDocTemplate(str(A.parent / "Helmet_Detection_Model_Comparison_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm, title="Faster R-CNN and YOLOv8 for Safety-Helmet Detection").build(s, onFirstPage=foot, onLaterPages=foot)
