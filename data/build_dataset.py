"""Build the synthetic ProcureGuard AI dataset.

Run from the project root:   python data/build_dataset.py

IMPORTANT: every message here is SYNTHETIC. Labels are assigned *by construction*
(the template that produced a message decides its label) and then documented in
data/LABELLING_GUIDE.md. They have NOT been annotated by independent humans.
The team should review a sample (see data/review_sample.csv) before reporting
results as final.

Outputs
  data/supplier_messages.csv   main dataset with train/val/test split
  data/challenge_set.csv       40 hand-written messages, never used for training
  data/review_sample.csv       60 random messages for the team's manual review
"""
from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path

SEED = 20261201
OUT = Path(__file__).resolve().parent
rng = random.Random(SEED)

FIRM, COND, NONE = "Firm", "Conditional", "No Commitment"
ACTIONS = {
    FIRM: "Record the promised timeline and monitor delivery against it.",
    COND: "Request clarification about the condition and ask for a confirmed delivery date.",
    NONE: "Follow up with the supplier for a confirmed delivery date.",
}

SUPPLIERS = [
    "Apex Precision Components", "Nova Castings Ltd", "Meridian Electronics",
    "Sunrise Fasteners", "Vertex Hydraulics", "Orion Steelworks", "Kaveri Polymers",
    "Zenith Wiring Systems", "Atlas Bearings Co", "Lotus Packaging Solutions",
    "Ironwood Alloys", "Helios Motors and Drives",
]
PRODUCTS = [
    "hydraulic valves", "bearing assemblies", "steel castings", "PCB boards",
    "aluminium extrusions", "gasket sets", "servo motors", "wiring harnesses",
    "M8 bolts", "brake pads", "rubber seals", "control panels", "copper busbars",
    "stainless steel flanges", "fuel injectors", "LED driver modules",
    "pneumatic cylinders", "gear shafts", "packaging cartons", "plastic housings",
]
QTYS = [50, 80, 100, 120, 150, 200, 250, 300, 500, 800, 1000, 1200, 2000]
UNITS = ["units", "pieces", "sets"]

TIMES = [  # (text in message, canonical)
    ("three days", "3 days"), ("5 working days", "5 working days"), ("seven days", "7 days"),
    ("7 days", "7 days"), ("ten days", "10 days"), ("two weeks", "2 weeks"),
    ("2 weeks", "2 weeks"), ("4 weeks", "4 weeks"), ("three weeks", "3 weeks"),
    ("48 hours", "48 hours"), ("10-12 days", "10-12 days"), ("one week", "1 week"),
    ("15 days", "15 days"), ("six weeks", "6 weeks"), ("14 working days", "14 working days"),
    ("two months", "2 months"), ("5-7 working days", "5-7 working days"),
    ("twelve days", "12 days"), ("ten working days", "10 working days"),
]
UPDATE_TIMES = ["two days", "24 hours", "three working days", "one week"]
LEAD_TIMES = ["8-10 weeks", "6 to 8 weeks", "4-6 weeks", "ten weeks"]
DATES = [
    "12 December", "15 December", "18 December 2026", "22 December", "28 December 2026",
    "5 January 2027", "10 January", "14 January 2027", "20 January", "3 February 2027",
    "9 February", "25 February 2027",
]

# --- condition categories: noun phrases (subject to / depending on), clauses
#     (if/once/provided + clause), and an "after ..." phrase -------------------
CONDITIONS = {
    "Stock availability": dict(
        np=["stock availability", "material availability", "availability of stock"],
        cl=["stock is available", "the material is available in our warehouse"],
        aft=["the stock is replenished"]),
    "Advance payment": dict(
        np=["receipt of the advance payment", "advance payment"],
        cl=["the advance payment is received", "we receive the advance payment"],
        aft=["receiving the advance payment"]),
    "Customs clearance": dict(
        np=["customs clearance", "customs approval"],
        cl=["customs clears the shipment on time", "the shipment clears customs"],
        aft=["customs clearance"]),
    "Transport availability": dict(
        np=["transport availability", "carrier schedules", "freight availability"],
        cl=["a freight slot is confirmed", "the carrier confirms the pickup"],
        aft=["the carrier confirms the pickup"]),
    "Customer approval": dict(
        np=["your approval of the drawings", "approval of the sample", "PO approval from your side"],
        cl=["you approve the drawings", "the sample is approved by your team"],
        aft=["receiving your approval"]),
    "Raw material supply": dict(
        np=["raw material supply", "timely supply of raw material"],
        cl=["our raw material shipment arrives on time", "the steel supply is received"],
        aft=["the raw material arrives at our plant"]),
    "Production capacity": dict(
        np=["production capacity", "machine availability"],
        cl=["we have free production capacity", "a machine slot is available"],
        aft=["the production slot opens up"]),
    "Weather": dict(
        np=["weather conditions", "favourable weather"],
        cl=["the weather permits", "there is no heavy rain"],
        aft=["the monsoon rains subside"]),
    "Quality inspection": dict(
        np=["final quality inspection clearance", "inspection clearance"],
        cl=["the final inspection is cleared", "the product passes quality inspection"],
        aft=["the final quality inspection"]),
}

# --- frames: (frame_id, text with slots) --------------------------------------
# slots: {qp}=quantity+product  {p}=product  {t}=duration  {d}=date  {tu}=update time
#        {lt}=lead time  {sub}="subject to X"  {dep}="depending on X"  {np}  {cl}  {aft}
FIRM_FRAMES = [
    "We confirm that the {p} will be delivered within {t}.",
    "Your order of {qp} is confirmed and will be dispatched within {t}.",
    "We guarantee delivery of the {qp} within {t}.",
    "The {qp} have been packed and will reach your plant within {t}.",
    "Please note that delivery of {p} is confirmed for {d}.",
    "We will deliver {qp} by {d}.",
    "Stock is available, and we confirm dispatch of {qp} within {t}.",
    "Materials are already in our warehouse. Delivery of the {p} will be completed within {t}.",
    "This is to confirm that the {p} shipment will arrive at your facility within {t} of the PO date.",
    "We are pleased to confirm delivery of {qp} in {t}.",
    "The consignment of {p} left our factory today and will be delivered in {t}.",
    "We commit to supplying {qp} within {t}, as per the agreed PO.",
    "Delivery schedule confirmed: {qp} on {d}.",
    "We will ship the {p} within {t}. A tracking number will be shared tomorrow.",
    "Production of the {p} is complete and delivery will be made within {t}.",
    "We assure you the {qp} will be at your dock within {t}. No further confirmation is needed from our side.",
    "As agreed, {qp} will be delivered within {t}.",
    "I confirm that we will dispatch the {p} in {t} as per your purchase order.",
    "Delivery of {p} is firmly scheduled within {t}.",
    "We will definitely deliver {qp} within {t}.",
    "Our logistics team has booked the truck, and the {p} will be delivered within {t}.",
    "Quality inspection of the {p} is cleared. Delivery will be done within {t}.",
    "Payment has been received, so we will dispatch the {qp} within {t}.",
    "Please be informed that the {p} order will be delivered on {d}, as confirmed.",
    "We have no pending issues; the {p} will be delivered within {t}.",
    "We will not delay this order: {qp} will be delivered within {t}.",
    "Delivery of the {p} is not a problem; we will deliver within {t}.",
    "We hereby confirm: {qp}, delivery within {t}, no conditions attached.",
    "Dispatch of {p} will take place on {d} without fail.",
    "The {p} will be delivered to your plant within {t}. Please arrange receiving staff.",
]
COND_FRAMES = [
    "We expect to deliver the {p} within {t}, {sub}.",
    "We can dispatch {qp} within {t} after {aft}.",
    "We will try to deliver the {p} within {t}, {dep}.",
    "Delivery of {qp} is likely within {t}, {sub}.",
    "We should be able to deliver within {t} if {cl}.",
    "The {p} should reach you in about {t}, once {cl}.",
    "We aim to ship {qp} within {t}, {sub}.",
    "Tentatively, delivery will be within {t}, {sub}.",
    "We hope to deliver the {p} by {d}, provided {cl}.",
    "Delivery is expected on {d}, but this depends on {np}.",
    "We will deliver {qp} within {t} provided {cl}.",
    "Delivery within {t} is possible, but only if {cl}.",
    "We estimate {t} for delivery of the {p}, {dep}.",
    "Our current plan is to deliver {qp} in {t}. However, this is {sub}.",
    "We may be able to supply the {p} within {t}, {sub}.",
    "Provided {cl}, we will deliver the {p} within {t}.",
    "If {cl}, delivery of {qp} will happen within {t}.",
    "Once {cl}, we will dispatch the {p}; transit takes about {t}.",
    "Delivery by {d} is our target, {sub}.",
    "We are planning to deliver within {t}, although this is {sub}.",
    "Expected delivery: {t}. Please note this is {sub}.",
    "We will do our best to deliver {qp} within {t}, {sub}.",
    "Delivery is possible in approximately {t}, {sub}.",
    "As of now, the {p} are expected within {t}, {dep}.",
    "We can commit to {t} only if {cl}.",
    "Dispatch of {qp} will start once {cl}, and delivery will follow within {t}.",
    "Our offer is to deliver within {t}, {sub}, otherwise the schedule will be revised.",
    "We will deliver the {p} as soon as {cl}.",
    "Delivery within {t} is not guaranteed; it depends on {np}.",
    "We cannot guarantee delivery of the {p} within {t} unless {cl}.",
    "We might be able to deliver {qp} within {t}, {dep}.",
]
NONE_FRAMES = [
    "We are currently checking material availability and will update you shortly.",
    "We are checking with our production team about the {p} and will revert within {tu}.",
    "We cannot confirm the delivery date for the {p} at this stage.",
    "Kindly note that we are unable to commit to a delivery date for {qp} right now.",
    "Your PO for {qp} has been received. We will share the delivery schedule soon.",
    "We will get back to you on the delivery timeline for the {p}.",
    "Our standard lead time for {p} is usually {lt}; please contact us for a specific quote.",
    "Please send us the technical drawings for the {p} so that we can review the order.",
    "We have received your enquiry for {qp} and our sales team will contact you.",
    "Delivery date is yet to be decided. We will keep you posted.",
    "The {p} order is under review; no delivery date is available at present.",
    "We are not in a position to give a delivery date for the {p}.",
    "Production planning for the {p} is in progress. We will inform you about the dispatch plan later.",
    "Thank you for your order of {qp}. We are working on it.",
    "Unfortunately, we cannot say when the {p} will be available.",
    "We will let you know the delivery plan after discussing with our logistics partner.",
    "Could you please confirm the quantity of {p} required? We will then check the schedule.",
    "We do not have any update on the {p} shipment yet.",
    "It is too early to give a delivery commitment for the {p}.",
    "We will not be able to confirm dispatch of {qp} until our management reviews the order.",
    "Lead time for {p} varies between {lt}. We will advise on your order shortly.",
    "The material for {p} is out of stock at the moment. We are checking alternatives.",
    "No delivery date has been fixed for the {p} order. We will call you.",
    "We are waiting for confirmation from our supplier and will inform you once we hear back.",
    "We have noted your request for early delivery of {p}; we are looking into it.",
    "Delivery update for the {p}: our team is reviewing the schedule, and details will follow.",
    "Please refer to our catalogue for typical delivery periods of {p}.",
    "We regret that we cannot promise any delivery within {t} for {qp}.",
]

NEUTRAL = [
    "Please find the PO reference {po} for your records.", "Thank you for your continued business.",
    "Let us know if you need any further details.", "Kindly acknowledge receipt of this email.",
    "Our plant will remain closed this Sunday.", "Please contact our sales desk if you have any questions.",
    "Reference: {po}.", "We appreciate your patience.",
]
PRICE = [
    "Please note that the unit price has been revised by {pct}% due to higher raw material cost.",
    "A revised price quotation is attached; rates have increased by {pct}%.",
    "The updated price list is effective from next month.",
]
QUALITY = [
    "We noticed a minor surface defect in the last lot and are investigating.",
    "Packaging damage was reported in the previous shipment; we are reviewing it with the carrier.",
    "The earlier batch had a dimensional deviation, which has been corrected.",
]
GREETINGS = ["Dear Team,", "Hello,", "Hi,", "Dear Procurement Team,", "Good morning,", "Dear Sir/Madam,", ""]
CLOSINGS = ["Regards,", "Best regards,", "Thanks,", "Sincerely,", "Warm regards,"]

FIELDS = [
    "message_id", "supplier_name", "received_date", "message", "delivery_timeline",
    "delivery_date", "quantity", "product", "commitment_status", "condition",
    "evidence", "recommended_action", "price_change_flag", "quality_issue_flag",
    "template_group", "split", "annotation_source",
]


def fill_frame(frame: str, label: str):
    """Fill one frame -> (core_text, meta)."""
    prod = rng.choice(PRODUCTS)
    n = rng.choice(QTYS)
    unit = rng.choice(UNITS)
    qp_style = rng.choice(["plain", "unit"])
    if qp_style == "plain":
        qp, qty_gold = f"{n} {prod}", f"{n}"
    else:
        qp, qty_gold = f"{n} {unit} of {prod}", f"{n} {unit}"
    t_text, t_canon = rng.choice(TIMES)
    date = rng.choice(DATES)
    cat = rng.choice(list(CONDITIONS)) if label == COND else None
    c = CONDITIONS[cat] if cat else None
    slots = dict(
        qp=qp, p=prod, t=t_text, d=date, tu=rng.choice(UPDATE_TIMES), lt=rng.choice(LEAD_TIMES),
    )
    if c:
        np_ = rng.choice(c["np"])
        slots.update(sub=f"subject to {np_}", dep=f"depending on {np_}", np=np_,
                     cl=rng.choice(c["cl"]), aft=rng.choice(c["aft"]))
    text = frame.format(**slots)
    uses = lambda s: "{" + s + "}" in frame  # noqa: E731
    meta = dict(
        product=prod,
        quantity=qty_gold if uses("qp") else "Not specified",
        delivery_timeline=t_canon if (uses("t") and label != NONE) else "Not specified",
        delivery_date=date if (uses("d") and label != NONE) else "Not specified",
        condition=cat if cat else "None",
    )
    meta["product"] = prod if (uses("p") or uses("qp")) else "Not specified"
    return text, meta


def wrap(core: str, supplier: str):
    parts, pf, qf = [], 0, 0
    g = rng.choice(GREETINGS)
    if g:
        parts.append(g)
    r = rng.random()
    po = f"PO-{rng.randint(10000, 99999)}"
    filler_before = filler_after = None
    if r < 0.45:
        filler_after = rng.choice(NEUTRAL).format(po=po)
    elif r < 0.60:
        filler_before = rng.choice(NEUTRAL).format(po=po)
    elif r < 0.72:
        filler_after = rng.choice(PRICE).format(pct=rng.choice([3, 4, 5, 6, 8, 10])); pf = 1
    elif r < 0.84:
        filler_after = rng.choice(QUALITY); qf = 1
    if filler_before:
        parts.append(filler_before)
    parts.append(core)
    if filler_after:
        parts.append(filler_after)
    if rng.random() < 0.75:
        parts.append(f"{rng.choice(CLOSINGS)} {supplier}")
    return " ".join(parts), pf, qf


def random_date():
    start = dt.date(2026, 6, 1)
    return (start + dt.timedelta(days=rng.randint(0, 182))).isoformat()


def make_main():
    plan = [(FIRM, FIRM_FRAMES, 165), (COND, COND_FRAMES, 175), (NONE, NONE_FRAMES, 160)]
    rows, seen, gid = [], set(), 0
    for label, frames, total in plan:
        n_fr = len(frames)
        counts = [total // n_fr + (1 if i < total % n_fr else 0) for i in range(n_fr)]
        # assign whole frames to splits (≈70/15/15 of frames), stratified by class
        order = list(range(n_fr))
        rng.shuffle(order)
        n_test, n_val = max(4, round(n_fr * 0.15)), max(4, round(n_fr * 0.15))
        split_of = {}
        for k, fi in enumerate(order):
            split_of[fi] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
        for fi, frame in enumerate(frames):
            gid += 1
            made = 0
            attempts = 0
            while made < counts[fi] and attempts < 500:
                attempts += 1
                supplier = rng.choice(SUPPLIERS)
                core, meta = fill_frame(frame, label)
                text, pf, qf = wrap(core, supplier)
                if text in seen:
                    continue
                seen.add(text)
                made += 1
                rows.append(dict(
                    supplier_name=supplier, received_date=random_date(), message=text,
                    delivery_timeline=meta["delivery_timeline"], delivery_date=meta["delivery_date"],
                    quantity=meta["quantity"], product=meta["product"], commitment_status=label,
                    condition=meta["condition"], evidence=core, recommended_action=ACTIONS[label],
                    price_change_flag=pf, quality_issue_flag=qf,
                    template_group=f"{label[:1]}{gid:03d}", split=split_of[fi],
                    annotation_source="synthetic-by-construction",
                ))
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["message_id"] = f"PG{i:04d}"
    return rows


# --- hand-written challenge set ----------------------------------------------
# (message, label, timeline, date, condition)
NS = "Not specified"
CHALLENGE = [
    # Firm
    ("Hi, quick update on PO 77120. The truck is loaded and on the road; you will have the 300 gear shafts at your gate in 3 days.", FIRM, "3 days", NS, "None"),
    ("We are happy to confirm that your order will reach your stores by 14 January 2027.", FIRM, NS, "14 January 2027", "None"),
    ("Order acknowledged. Delivery: 5 working days from today, firm.", FIRM, "5 working days", NS, "None"),
    ("The goods are ready and shipping tomorrow. They will be with you within 2 days of dispatch.", FIRM, "2 days", NS, "None"),
    ("We have dispatched the consignment of rubber seals this morning. It will be delivered to your warehouse in 48 hours.", FIRM, "48 hours", NS, "None"),
    ("I can promise that the 150 control panels will be at your site on 3 December.", FIRM, NS, "3 December", "None"),
    ("Delivery of the copper busbars is locked in for next week, no changes expected.", FIRM, "next week", NS, "None"),
    ("Please be assured, your 500 gaskets will be supplied within 10 days as per contract.", FIRM, "10 days", NS, "None"),
    ("Update: the shipment cleared customs yesterday, so the delivery will take place in 2 days.", FIRM, "2 days", NS, "None"),
    ("We shall deliver the entire lot of brake pads in 2 weeks. This is our final commitment.", FIRM, "2 weeks", NS, "None"),
    ("Our warehouse has everything in stock; your 40 flanges will leave today and arrive within 24 hours.", FIRM, "24 hours", NS, "None"),
    ("As discussed on the call, delivery will be completed in 7 days. No conditions apply.", FIRM, "7 days", NS, "None"),
    ("The vendor confirmed the slot and the cargo is scheduled to land at your dock on 20 December.", FIRM, NS, "20 December", "None"),
    # Conditional
    ("Delivery in around 10 days looks feasible, provided the steel coils reach us by Friday.", COND, "10 days", NS, "Raw material supply"),
    ("If the bank confirms the advance transfer today, we will ship within 4 days.", COND, "4 days", NS, "Advance payment"),
    ("It might take about two weeks, though that depends on how quickly the port clears it.", COND, "2 weeks", NS, "Customs clearance"),
    ("We are planning to complete delivery by 28 December, weather permitting.", COND, NS, "28 December", "Weather"),
    ("Your order may be delivered in 3 weeks. The date will move if the raw material is delayed.", COND, "3 weeks", NS, "Raw material supply"),
    ("Dispatch is possible by 10 January subject to our getting the revised drawings signed off by your engineers.", COND, NS, "10 January", "Customer approval"),
    ("We will ship in a week, as long as the freight forwarder keeps the booked slot.", COND, "1 week", NS, "Transport availability"),
    ("We estimate roughly 15 days for delivery, assuming there is no further machine breakdown.", COND, "15 days", NS, "Production capacity"),
    ("Our team will try to meet your requested date of 5 December, though no guarantee is given.", COND, NS, "5 December", "None"),
    ("Delivery within 6 weeks should be achievable once the tooling is approved.", COND, "6 weeks", NS, "Customer approval"),
    ("Delivery in 3 to 4 days is likely unless the transporters' strike continues.", COND, "3-4 days", NS, "Transport availability"),
    ("We can deliver 2,000 packaging cartons within 12 days if you release the advance.", COND, "12 days", NS, "Advance payment"),
    ("Estimated delivery is 9 working days; this depends on customs processing at the port.", COND, "9 working days", NS, "Customs clearance"),
    ("We intend to dispatch next week. The final date will depend on the inspection results.", COND, "next week", NS, "Quality inspection"),
    ("Delivery should be with you in about 5 days, pending final quality inspection.", COND, "5 days", NS, "Quality inspection"),
    # No commitment
    ("Thanks for the PO. Our planners are still working out the schedule, so I cannot tell you a date today.", NONE, NS, NS, "None"),
    ("We will revert with the dispatch plan after the review meeting on Thursday.", NONE, NS, NS, "None"),
    ("Kindly share the revised specification. We will look at delivery once we have it.", NONE, NS, NS, "None"),
    ("Apologies, we're unable to quote any delivery period for these items at present.", NONE, NS, NS, "None"),
    ("Standard delivery for this product line is 6-8 weeks. Please send an enquiry for exact timing.", NONE, NS, NS, "None"),
    ("I have forwarded your request for expedited delivery to the production head.", NONE, NS, NS, "None"),
    ("There is currently a shortage of aluminium, so we do not know when we can ship.", NONE, NS, NS, "None"),
    ("Your order is in our system. Someone from logistics will contact you.", NONE, NS, NS, "None"),
    ("We have not been able to fix a dispatch date because the customer drawings are pending.", NONE, NS, NS, "None"),
    ("Hello, could you tell me which delivery address to use for the order? Thanks.", NONE, NS, NS, "None"),
    ("Production is running behind. Please do not expect any shipment this month.", NONE, NS, NS, "None"),
    ("Pricing is attached. Delivery terms will be discussed at the next meeting.", NONE, NS, NS, "None"),
]


def make_challenge():
    rows = []
    for i, (msg, label, tl, dd, cond) in enumerate(CHALLENGE, 1):
        rows.append(dict(
            message_id=f"CH{i:03d}", supplier_name="Challenge sample", received_date="",
            message=msg, delivery_timeline=tl, delivery_date=dd, quantity="", product="",
            commitment_status=label, condition=cond, evidence=msg,
            recommended_action=ACTIONS[label], price_change_flag=0, quality_issue_flag=0,
            template_group=f"CH{i:03d}", split="challenge", annotation_source="hand-written",
        ))
    return rows


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    main_rows = make_main()
    chal = make_challenge()
    write(OUT / "supplier_messages.csv", main_rows)
    write(OUT / "challenge_set.csv", chal)
    sample = rng.sample(main_rows, 60)
    with open(OUT / "review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "message", "label_by_construction", "reviewer_label", "agree_yes_no", "comment"])
        for r in sample:
            w.writerow([r["message_id"], r["message"], r["commitment_status"], "", "", ""])
    from collections import Counter
    print("main:", len(main_rows), Counter(r["commitment_status"] for r in main_rows))
    print("splits:", Counter(r["split"] for r in main_rows))
    print("split x class:", Counter((r["split"], r["commitment_status"]) for r in main_rows))
    print("challenge:", len(chal), Counter(r["commitment_status"] for r in chal))


if __name__ == "__main__":
    main()
