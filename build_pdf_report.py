import os
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Helmet Object Detection: Faster R-CNN vs. YOLOv8 Deep Engineering Report")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.6)
            self.line(54, 744, 558, 744)
        
        # Footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.drawString(54, 36, "Confidential - Final Research & Engineering Report")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.6)
        self.line(54, 48, 558, 48)
        self.restoreState()


def build_pdf(filename="HELMET_DETECTION_DEEP_ANALYSIS_REPORT.pdf"):
    pdf_path = PROJECT_ROOT / filename
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#475569"),
        spaceAfter=15,
    )
    h1_style = ParagraphStyle(
        'H1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=8,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        'H2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0369A1"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        'Bullet',
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=4,
    )
    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
    )
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor("#0F172A"),
    )
    table_header = ParagraphStyle(
        'TableHeader',
        parent=table_cell,
        fontName='Helvetica-Bold',
        textColor=colors.white,
    )
    caption_style = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
        alignment=1,  # Center
        spaceBefore=4,
        spaceAfter=8,
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("Comprehensive Project Analysis: Helmet Object Detection", title_style))
    story.append(Paragraph("In-Depth Architectural Study, Training Dynamics, Metric Evaluation, and Benchmark Analysis: Faster R-CNN vs. YOLOv8", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceBefore=0, spaceAfter=14))

    # Executive Overview
    story.append(Paragraph("1. Executive Summary & Problem Formulation", h1_style))
    exec_summary = (
        "This project investigates vision-based safety compliance by detecting motorcycle/construction helmets (<b>hat</b>) "
        "and human subjects (<b>person</b>) in real-world environments. Automated helmet verification requires high spatial accuracy "
        "to avoid false alarms on complex backgrounds, alongside rapid inference capabilities for live video feeds. "
        "To rigorously study these engineering trade-offs, we implemented and benchmarked two state-of-the-art architectures: "
        "<b>Faster R-CNN with ResNet-50 Feature Pyramid Networks (FPN)</b> (a heavy two-stage detector) and "
        "<b>YOLOv8 Nano (yolov8n)</b> (an ultra-lightweight one-stage detector). Both models were trained and fine-tuned on the "
        "identical Pascal VOC helmet dataset and benchmarked on an unseen holdout test set of 1,517 images containing 24,435 target instances."
    )
    story.append(Paragraph(exec_summary, body_style))

    # Section 2: Why these models
    story.append(Paragraph("2. Architectural Foundations: Why These Two Models?", h1_style))
    models_why = (
        "The selection of Faster R-CNN and YOLOv8 embodies the classic computer vision paradigm comparison: "
        "<b>Two-Stage Region-Based Precision vs. One-Stage Single-Shot Efficiency</b>."
    )
    story.append(Paragraph(models_why, body_style))
    
    frcnn_why = (
        "<b>A. Faster R-CNN (ResNet-50 FPN - 41.3M Parameters):</b><br/>"
        "&bull; <i>Backbone & Feature Pyramid Network:</i> Deep ResNet-50 extracts multi-scale pyramidal features (P2 to P6), allowing small objects like helmets to retain fine spatial detail while larger person silhouettes utilize high-level semantic context.<br/>"
        "&bull; <i>Two-Stage Decoupling:</i> Stage 1 employs a lightweight Region Proposal Network (RPN) to scan anchor boxes and propose regions of interest. Stage 2 executes RoIAlign to sample features precisely from proposal coordinates, followed by dedicated Fully Connected layers for classification and bounding box regression. This two-stage separation provides exceptional boundary localization."
    )
    story.append(Paragraph(frcnn_why, bullet_style))

    yolo_why = (
        "<b>B. YOLOv8 Nano (yolov8n - 3.13M Parameters):</b><br/>"
        "&bull; <i>Anchor-Free Architecture:</i> Unlike earlier anchor-based detectors, YOLOv8 directly predicts the center and offsets of bounding boxes, removing hand-tuned anchor hyperparameter dependencies.<br/>"
        "&bull; <i>Decoupled Head:</i> Separates object classification and regression tasks into distinct convolutional branches, preventing task conflict.<br/>"
        "&bull; <i>Task-Aligned Assigner & Distribution Focal Loss (DFL):</i> Dynamically balances classification confidence and IoU overlap to optimize box boundaries in a unified, single forward pass."
    )
    story.append(Paragraph(yolo_why, bullet_style))

    # Section 3: Dataset & Augmentations
    story.append(Paragraph("3. Dataset Distribution, Augmentation Dynamics, & Class Sanitization", h1_style))
    data_intro = (
        "The project utilizes the <b>VOC2028 Helmet Detection Dataset</b>, structured into Pascal VOC XML annotations. "
        "The data splits were rigorously maintained to prevent data leakage:"
    )
    story.append(Paragraph(data_intro, body_style))

    # Split table
    split_data = [
        [Paragraph("Dataset Partition", table_header), Paragraph("Image Count", table_header), Paragraph("Role in Lifecycle", table_header)],
        [Paragraph("Training Set (train)", table_cell_bold), Paragraph("5,457 images", table_cell), Paragraph("Backpropagation gradient calculation & parameter tuning", table_cell)],
        [Paragraph("Validation Set (val)", table_cell_bold), Paragraph("607 images", table_cell), Paragraph("Unbiased loss tracking, checkpoint selection, early stopping", table_cell)],
        [Paragraph("Test Set (test)", table_cell_bold), Paragraph("1,517 images", table_cell), Paragraph("Strict holdout benchmark for final model comparison", table_cell)],
        [Paragraph("Total Dataset", table_cell_bold), Paragraph("7,581 images", table_cell), Paragraph("Total annotated images across the repository", table_cell)],
    ]
    t_split = Table(split_data, colWidths=[110, 85, 309])
    t_split.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E3A8A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_split)
    story.append(Spacer(1, 8))

    aug_desc = (
        "<b>Strict Class Sanitization:</b> The raw annotations contained extraneous labels, including occasional <code>dog</code> annotations. "
        "To ensure pure model specialization, our data loaders strictly filtered for <code>CLASS_TO_ID = {'hat': 1, 'person': 2}</code>. "
        "Any non-target class tag was instantly bypassed and omitted from label tensors.<br/><br/>"
        "<b>Dynamic In-Memory Data Augmentation:</b> Instead of statically creating duplicate image files that clutter disk space, "
        "augmentations were executed dynamically on-the-fly during training batches in memory:<br/>"
        "&bull; <i>Random Horizontal Flip (p=0.5):</i> Mirrored both image pixels and coordinate boundaries (<code>xmin' = width - xmax</code>).<br/>"
        "&bull; <i>Dynamic Brightness Adjustment (p=0.3):</i> Scaled intensities between 0.7x and 1.3x to simulate varied daylight and night conditions.<br/>"
        "&bull; <i>Gaussian Blur (p=0.2):</i> Convolved 5x5 kernels (&sigma;=0.5 to 1.5) to prepare models for camera defocus and motion blur.<br/>"
        "&bull; <i>Contrast Jitter (p=0.2):</i> Varied contrast (0.8x to 1.2x) to handle shadows and direct sunlight glare."
    )
    story.append(Paragraph(aug_desc, body_style))

    # Add sample augmentations image
    aug_img_path = PROJECT_ROOT / "outputs" / "sample_augmentations.png"
    if aug_img_path.is_file():
        story.append(Spacer(1, 4))
        story.append(Image(str(aug_img_path), width=6.8*inch, height=1.5*inch))
        story.append(Paragraph("Figure 1: Side-by-side visual inspection of dynamic photometric and geometric augmentations.", caption_style))

    story.append(PageBreak())

    # Section 4: Training & Validation Dynamics
    story.append(Paragraph("4. Training Execution & Weight Tuning Mechanics", h1_style))
    train_text = (
        "Training a deep neural network is the mathematical process of adjusting millions of continuous weights and biases "
        "so that the difference between the model's predictions and ground truth annotations approaches a local minimum."
    )
    story.append(Paragraph(train_text, body_style))

    # Hyperparameter comparison table
    param_data = [
        [Paragraph("Training Hyperparameter", table_header), Paragraph("Faster R-CNN Setup", table_header), Paragraph("YOLOv8 Nano Setup", table_header), Paragraph("Engineering Rationale", table_header)],
        [Paragraph("Optimizer", table_cell_bold), Paragraph("SGD (Momentum=0.9, Weight Decay=5e-4)", table_cell), Paragraph("AdamW (Weight Decay=5e-4)", table_cell), Paragraph("SGD provides superior generalization for 2-stage CNNs; AdamW provides fast convergence for YOLO", table_cell)],
        [Paragraph("Base Learning Rate", table_cell_bold), Paragraph("0.005 (StepLR decay 0.1 at ep 3)", table_cell), Paragraph("0.010 with Cosine Decay to 0.0001", table_cell), Paragraph("Gradual decay prevents weight oscillation around the local minimum", table_cell)],
        [Paragraph("Batch Size", table_cell_bold), Paragraph("4 (Gradient clipping max_norm=10)", table_cell), Paragraph("16", table_cell), Paragraph("Faster R-CNN RoI proposals consume significant VRAM; YOLO handles higher density", table_cell)],
        [Paragraph("Precision Mode", table_cell_bold), Paragraph("Automatic Mixed Precision (AMP FP16)", table_cell), Paragraph("AMP FP16 with Scaled Gradients", table_cell), Paragraph("Leverages RTX 5050 Tensor Cores, cutting memory by ~50% and doubling speed", table_cell)],
        [Paragraph("Epoch Count", table_cell_bold), Paragraph("5 Epochs (~12 hours total)", table_cell), Paragraph("15 Epochs (~25 minutes total)", table_cell), Paragraph("ResNet-50 pre-trained COCO backbone converges quickly on heavy transfer learning", table_cell)],
    ]
    t_param = Table(param_data, colWidths=[95, 120, 105, 184])
    t_param.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E3A8A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_param)
    story.append(Spacer(1, 8))

    tuning_desc = (
        "<b>The Weight Tuning Cycle:</b> In each step, four operations occur:<br/>"
        "1. <i>Forward Pass:</i> The network ingests images and outputs bounding box coordinates and class probability logits.<br/>"
        "2. <i>Loss Function Formulation:</i> For Faster R-CNN, loss is composite: <code>L = L_cls + L_box + L_obj + L_rpn_box</code>. "
        "For YOLOv8, loss balances box IoU (CIoU), Distribution Focal Loss (DFL), and class cross-entropy.<br/>"
        "3. <i>Backpropagation:</i> <code>losses.backward()</code> computes the exact gradient of the loss with respect to all 41.3M weights.<br/>"
        "4. <i>Gradient Descent Update:</i> <code>optimizer.step()</code> nudges weights along the negative gradient: "
        "<code>W_new = W_old - &eta; &times; &nabla;L</code>.<br/><br/>"
        "<b>The Critical Role of the Validation Set in Checkpointing:</b><br/>"
        "If a model trains solely on training loss, it will eventually memorize noise (overfitting). "
        "At the conclusion of each epoch, the model evaluated against the <b>unseen 607 validation images</b>. "
        "Only when the validation loss reached a new historical low did the system checkpoint the weights as <b><code>best_model.pth</code></b> (Faster R-CNN) "
        "or <b><code>best.pt</code></b> (YOLOv8). This guarantees that the final model represents <b>optimal generalization</b>, not overfitted training artifacts."
    )
    story.append(Paragraph(tuning_desc, body_style))

    # Section 5: Loss Curves and Training Graphs
    story.append(Spacer(1, 6))
    story.append(Paragraph("5. Training Convergence Curves & Diagnostics", h1_style))

    rcnn_curve_path = PROJECT_ROOT / "outputs" / "rcnn" / "training_curves.png"
    yolo_curve_path = PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "results.png"

    diag_tables = []
    if rcnn_curve_path.is_file() and yolo_curve_path.is_file():
        img_rcnn = Image(str(rcnn_curve_path), width=3.3*inch, height=1.9*inch)
        img_yolo = Image(str(yolo_curve_path), width=3.3*inch, height=1.9*inch)
        grid_data = [
            [img_rcnn, img_yolo],
            [Paragraph("Figure 2A: Faster R-CNN Train vs. Val Loss Progression", caption_style),
             Paragraph("Figure 2B: YOLOv8 Metric & Loss Evolution (15 Epochs)", caption_style)]
        ]
        t_grid = Table(grid_data, colWidths=[3.4*inch, 3.4*inch])
        t_grid.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(t_grid)

    story.append(PageBreak())

    # Section 6: Testing & Evaluation Metrics
    story.append(Paragraph("6. Strict Test Set Evaluation (Holdout 1,517 Images)", h1_style))
    test_intro = (
        "Once training finalized, both models were frozen and evaluated against the <b>1,517 holdout test images</b> "
        "(containing 24,435 ground-truth annotations: 1,877 helmets and 22,558 persons). "
        "Standardized COCO Mean Average Precision (mAP) metrics were computed to guarantee an impartial benchmark."
    )
    story.append(Paragraph(test_intro, body_style))

    # Metric comparison table
    metric_table_data = [
        [Paragraph("Metric", table_header), Paragraph("Faster R-CNN (ResNet-50)", table_header), Paragraph("YOLOv8 Nano (yolov8n)", table_header), Paragraph("Absolute & Relative Delta", table_header), Paragraph("Architectural Insight", table_header)],
        [Paragraph("mAP@50 (Overall)", table_cell_bold), Paragraph("<b>91.79%</b> (0.9179)", table_cell), Paragraph("91.29% (0.9129)", table_cell), Paragraph("+0.50% (Faster R-CNN)", table_cell), Paragraph("Both models detect helmets and people with extraordinary reliability at standard overlap.", table_cell)],
        [Paragraph("mAP (0.50:0.95)", table_cell_bold), Paragraph("<b>58.66%</b> (0.5866)", table_cell), Paragraph("58.11% (0.5811)", table_cell), Paragraph("+0.55% (Faster R-CNN)", table_cell), Paragraph("Average precision integrated across strict thresholds (IoU 0.50 to 0.95 in 0.05 increments).", table_cell)],
        [Paragraph("mAP@75 (Strict)", table_cell_bold), Paragraph("<b>62.15%</b> (0.6215)", table_cell), Paragraph("60.37% (0.6037)", table_cell), Paragraph("+1.78% (Faster R-CNN)", table_cell), Paragraph("Noticeable gap: Faster R-CNN's RoIAlign produces tighter, more precise box borders.", table_cell)],
        [Paragraph("Hat Class AP (50:95)", table_cell_bold), Paragraph("<b>70.26%</b> (0.7026)", table_cell), Paragraph("69.60% (0.6960)", table_cell), Paragraph("+0.66% (Faster R-CNN)", table_cell), Paragraph("High performance on small/medium targets due to multi-scale feature pyramid pooling.", table_cell)],
        [Paragraph("Person Class AP (50:95)", table_cell_bold), Paragraph("<b>47.06%</b> (0.4706)", table_cell), Paragraph("46.62% (0.4662)", table_cell), Paragraph("+0.44% (Faster R-CNN)", table_cell), Paragraph("Lower AP reflects dense crowd overlaps where human bodies partially occlude one another.", table_cell)],
    ]
    t_metric = Table(metric_table_data, colWidths=[90, 100, 95, 95, 124])
    t_metric.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E3A8A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_metric)
    story.append(Spacer(1, 8))

    # Add comparison chart image
    chart1_path = PROJECT_ROOT / "outputs" / "comparison_map_chart.png"
    if chart1_path.is_file():
        story.append(Image(str(chart1_path), width=6.8*inch, height=3.3*inch))
        story.append(Paragraph("Figure 3: Benchmark comparison of Mean Average Precision (mAP) scores across standard and strict IoU thresholds.", caption_style))

    story.append(PageBreak())

    # Section 7: Operational Efficiency & Confusion Matrix
    story.append(Paragraph("7. Operational Efficiency, Latency, & Error Distributions", h1_style))
    eff_desc = (
        "In production engineering, accuracy cannot be analyzed in isolation from system throughput, compute power, and memory constraints. "
        "The table below illuminates the dramatic contrast in runtime performance:"
    )
    story.append(Paragraph(eff_desc, body_style))

    eff_data = [
        [Paragraph("Operational Attribute", table_header), Paragraph("Faster R-CNN (ResNet-50)", table_header), Paragraph("YOLOv8 Nano (yolov8n)", table_header), Paragraph("System Impact", table_header)],
        [Paragraph("Total Parameters", table_cell_bold), Paragraph("41,357,406 (~41.4 Million)", table_cell), Paragraph("3,132,950 (~3.13 Million)", table_cell), Paragraph("YOLO requires <b>13.2x fewer parameters</b>", table_cell)],
        [Paragraph("Weights File Size", table_cell_bold), Paragraph("165.8 MB (.pth)", table_cell), Paragraph("6.5 MB (.pt)", table_cell), Paragraph("YOLO is <b>25.5x more compact</b> on disk/flash", table_cell)],
        [Paragraph("Inference Time / Frame", table_cell_bold), Paragraph("~35 - 45 milliseconds", table_cell), Paragraph("<b>~8.2 milliseconds</b>", table_cell), Paragraph("YOLO processes frames <b>4.5x faster</b>", table_cell)],
        [Paragraph("Throughput (FPS)", table_cell_bold), Paragraph("~22 - 28 FPS", table_cell), Paragraph("<b>~120+ FPS</b>", table_cell), Paragraph("YOLO enables multi-stream real-time CCTV analysis", table_cell)],
        [Paragraph("Training Duration", table_cell_bold), Paragraph("~12 Hours (5 epochs)", table_cell), Paragraph("<b>~25 Minutes (15 epochs)</b>", table_cell), Paragraph("YOLO trains <b>~28x faster</b> on RTX 5050", table_cell)],
    ]
    t_eff = Table(eff_data, colWidths=[105, 125, 120, 154])
    t_eff.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E3A8A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_eff)
    story.append(Spacer(1, 8))

    chart2_path = PROJECT_ROOT / "outputs" / "comparison_efficiency_chart.png"
    cm_path = PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "confusion_matrix_normalized.png"
    if chart2_path.is_file() and cm_path.is_file():
        img_eff = Image(str(chart2_path), width=3.4*inch, height=1.9*inch)
        img_cm = Image(str(cm_path), width=3.2*inch, height=1.9*inch)
        g_data = [
            [img_eff, img_cm],
            [Paragraph("Figure 4A: Operational Efficiency & Disk Footprint", caption_style),
             Paragraph("Figure 4B: Normalized Confusion Matrix (YOLOv8)", caption_style)]
        ]
        t_cm = Table(g_data, colWidths=[3.4*inch, 3.4*inch])
        t_cm.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(t_cm)

    # Section 8: Repository Architecture
    story.append(Spacer(1, 4))
    story.append(Paragraph("8. Repository Architecture & File Artifact Mapping", h1_style))
    repo_desc = (
        "To guarantee complete clarity and reproducibility, the project repository is cleanly partitioned into modular structures:"
    )
    story.append(Paragraph(repo_desc, body_style))

    file_mapping = [
        [Paragraph("Directory / File Path", table_header), Paragraph("Component Role", table_header), Paragraph("Detailed Description & Contents", table_header)],
        [Paragraph("Dataset/rcnn_dataset/", table_cell_bold), Paragraph("VOC Source Data", table_cell), Paragraph("Original VOC annotations, JPEGImages, and split lists (train, val, test).", table_cell)],
        [Paragraph("Dataset/yolo_dataset/", table_cell_bold), Paragraph("YOLO Dataset", table_cell), Paragraph("Normalized coordinate labels (.txt), images, and data.yaml generated via converter.", table_cell)],
        [Paragraph("rcnn_codes/rcnn_dataset.py", table_cell_bold), Paragraph("R-CNN Data Loader", table_cell), Paragraph("VOC XML parser, dynamic flips/brightness/blur augmentations, and PyTorch DataLoader.", table_cell)],
        [Paragraph("rcnn_codes/rcnn_model.py", table_cell_bold), Paragraph("Model Definition", table_cell), Paragraph("Constructs Faster R-CNN (ResNet-50 FPN) and adapts ROI predictor to 3 target classes.", table_cell)],
        [Paragraph("rcnn_codes/rcnn_train.py", table_cell_bold), Paragraph("Training Driver", table_cell), Paragraph("Executes training loop with AMP FP16, checkpoints, and validation loss tracking.", table_cell)],
        [Paragraph("rcnn_codes/rcnn_evaluate.py", table_cell_bold), Paragraph("Benchmark Suite", table_cell), Paragraph("Computes test-set mAP, mAP@50, mAP@75, and per-class AP via torchmetrics.", table_cell)],
        [Paragraph("rcnn_codes/rcnn_test_single_image.py", table_cell_bold), Paragraph("Inference Engine", table_cell), Paragraph("Visual tester drawing green (helmet) and blue (person) bounding boxes.", table_cell)],
        [Paragraph("yolo_codes/yolo_convert_dataset.py", table_cell_bold), Paragraph("Format Converter", table_cell), Paragraph("Transforms Pascal VOC XML bounding boxes into normalized YOLO txt format.", table_cell)],
        [Paragraph("yolo_codes/yolo_train.py", table_cell_bold), Paragraph("YOLO Training", table_cell), Paragraph("Ultralytics training script supporting resume, custom workers, and model sizes.", table_cell)],
        [Paragraph("yolo_codes/yolo_evaluate.py", table_cell_bold), Paragraph("YOLO Evaluator", table_cell), Paragraph("Evaluates best.pt on the test split, outputting mAP metrics and PR curves.", table_cell)],
        [Paragraph("outputs/rcnn/best_model.pth", table_cell_bold), Paragraph("Final RCNN Weights", table_cell), Paragraph("<b>Best Faster R-CNN checkpoint</b> (165.8 MB) selected by lowest validation loss.", table_cell)],
        [Paragraph("outputs/yolo/train_run/weights/best.pt", table_cell_bold), Paragraph("Final YOLO Weights", table_cell), Paragraph("<b>Best YOLOv8 Nano checkpoint</b> (6.5 MB) selected by highest validation mAP.", table_cell)],
    ]
    t_files = Table(file_mapping, colWidths=[140, 100, 264])
    t_files.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E3A8A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_files)

    # Section 9: Strategic Recommendations & Conclusion
    story.append(Spacer(1, 8))
    story.append(Paragraph("9. Key Takeaways & Deployment Strategy", h1_style))
    conclusion = (
        "<b>1. Accuracy vs. Speed Trade-Off:</b> Faster R-CNN provides the highest overall accuracy (<b>91.79% mAP@50</b> and <b>62.15% mAP@75</b>) "
        "owing to its two-stage proposal refinement. However, YOLOv8 Nano achieves an astonishingly competitive <b>91.29% mAP@50</b> "
        "(within 0.5% delta) while requiring only a fraction of the compute resources.<br/><br/>"
        "<b>2. Production Selection Guideline:</b><br/>"
        "&bull; <i>Deploy Faster R-CNN if:</i> The pipeline conducts offline forensic analysis, workplace safety inspection audits from high-resolution still photographs, "
        "or scenarios where boundary localization precision takes absolute precedence over latency.<br/>"
        "&bull; <i>Deploy YOLOv8 if:</i> The deployment targets live CCTV streams, edge computing hardware (e.g. NVIDIA Jetson, mobile chips, or drones), "
        "where 120 FPS real-time responsiveness and compact 6.5 MB memory footprints are mandatory."
    )
    story.append(Paragraph(conclusion, body_style))

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF generation complete: {pdf_path.resolve()}")

if __name__ == "__main__":
    build_pdf()

