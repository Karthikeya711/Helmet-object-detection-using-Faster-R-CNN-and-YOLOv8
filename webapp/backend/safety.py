"""Turns detections into a safety report using fixed, explainable rules."""
from . import config

SMALL_HEAD_PX = 20

CAVEATS = [
    "The model can miss heads, especially small, distant, hidden or poorly lit ones. "
    "This report cannot certify that a site is safe.",
    "Only head protection is checked. Vests, harnesses, footwear and other hazards are not assessed.",
    "A helmet that is held or placed nearby may be counted as if it were worn.",
]


def classify(detections, threshold, floor):
    """Attach a status to each detection and drop the ones too weak to show."""
    shown = []
    for det in detections:
        if det["score"] >= threshold:
            status = "helmet" if det["label"] == "helmet" else "violation"
        elif det["label"] == "bare" and det["score"] >= floor:
            status = "uncertain"
        else:
            continue
        shown.append({**det, "status": status})
    return shown


def _severity(violations, compliance):
    if violations >= 5 or compliance < 70:
        return "High"
    if violations >= 2 or compliance < 90:
        return "Moderate"
    return "Low"


def _verdict(helmets, violations, uncertain):
    """Return (level, title, summary, severity, compliance)."""
    heads = helmets + violations
    compliance = round(100 * helmets / heads, 1) if heads else None
    if violations:
        severity = _severity(violations, compliance)
        return ("violation", "Helmet violation detected",
                f"{violations} of {heads} detected heads have no helmet.", severity, compliance)
    if uncertain:
        return ("check", "Manual check needed",
                f"{uncertain} possible bare head(s) could not be confirmed.", None, compliance)
    if helmets:
        return ("clear", "No violations detected",
                f"All {helmets} detected head(s) are wearing helmets.", None, compliance)
    return ("unknown", "Cannot assess",
            "No heads were detected. Try a closer or better-lit view.", None, compliance)


def _actions(level, severity, uncertain):
    actions = []
    if level == "violation":
        if severity == "High":
            actions.append("Pause work in the affected area until everyone there is wearing a helmet.")
        actions.append("Give a helmet to each worker marked in red and confirm it is fitted correctly.")
        actions.append("Record the incident and cover head protection in the next toolbox talk.")
        if severity != "Low":
            actions.append("Add helmet checks at the site entry and keep spare helmets there.")
    elif level == "check":
        actions.append("Have a supervisor check the people marked in amber.")
    elif level == "clear":
        actions.append("Continue routine checks. Recheck when shifts change or new crews arrive.")
    else:
        actions.append("Retake the photo closer to the workers, in better light.")
    if uncertain and level == "violation":
        actions.append("Also verify the amber detections in person.")
    return actions


def image_report(detections, model_key, threshold):
    """detections come from a detector; returns statuses plus the written report."""
    floor = min(config.UNCERTAIN_FLOOR[model_key], threshold)
    shown = classify(detections, threshold, floor)
    count = {s: sum(d["status"] == s for d in shown) for s in ("helmet", "violation", "uncertain")}
    level, title, summary, severity, compliance = _verdict(
        count["helmet"], count["violation"], count["uncertain"])

    caveats = list(CAVEATS)
    small = sum((d["box"][3] - d["box"][1]) < SMALL_HEAD_PX for d in shown)
    if small:
        caveats.insert(0, f"{small} detected head(s) are under {SMALL_HEAD_PX} pixels tall. "
                          "Results at this size are much less reliable.")

    return {
        "detections": shown,
        "report": {
            "level": level, "title": title, "summary": summary, "severity": severity,
            "compliance": compliance,
            "heads": count["helmet"] + count["violation"],
            "helmets": count["helmet"], "violations": count["violation"],
            "uncertain": count["uncertain"],
            "actions": _actions(level, severity, count["uncertain"]),
            "caveats": caveats,
        },
    }


def video_report(helmet_tracks, violation_tracks, duration):
    """Summarise tracked heads. Counts are estimates because tracking can split a person."""
    level, title, summary, severity, compliance = _verdict(helmet_tracks, violation_tracks, 0)
    if level == "violation":
        summary = (f"About {violation_tracks} of {helmet_tracks + violation_tracks} tracked heads "
                   "appeared without a helmet.")
    elif level == "clear":
        summary = f"All of about {helmet_tracks} tracked head(s) were wearing helmets."
    elif level == "unknown":
        summary = "No head stayed in view long enough to be assessed."
    return {
        "level": level, "title": title, "summary": summary, "severity": severity,
        "compliance": compliance, "heads": helmet_tracks + violation_tracks,
        "helmets": helmet_tracks, "violations": violation_tracks, "uncertain": 0,
        "duration": round(duration, 1),
        "actions": _actions(level, severity, 0),
        "caveats": ["Head counts are estimates: a person who is lost and found again is counted twice."]
                   + CAVEATS,
    }
