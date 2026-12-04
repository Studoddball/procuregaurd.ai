"""Dataset v2: the original 500 template messages + ~990 new Indian-context template messages.

Run from the project root (after, or instead of, build_dataset.py):
    python data/build_dataset_v2.py

What it does
  * Re-creates the original 500 messages exactly (same seed) from build_dataset.make_main().
  * Adds ~990 NEW messages from NEW frames written in Indian business English (no Hinglish):
    Indian suppliers, products and units (nos / pcs / kg / MT), Indian date formats
    (12th January 2027, 18/01/2027, 25-Jan-2027), e-way bill / GST / transporter / monsoon
    context, and Indian-style greetings and closings.
  * Splits by whole frame (template group), exactly like v1, so no template is shared
    between train / val / test. The original 500 keep their old split.
  * Writes data/supplier_messages.csv (1,490 rows), data/review_sample.csv and archives
    the original file once as data/supplier_messages_v1.csv.

These are STILL synthetic, template-generated messages whose labels come from the template.
More rows from more templates add variety, not realism - see data/DATASET_CARD.md.
"""
from __future__ import annotations

import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import build_dataset as bd   # same folder; seeds its own RNG at import, so make_main() is reproducible

OUT = Path(__file__).resolve().parent
rng = random.Random(20261204)
FIRM, COND, NONE = bd.FIRM, bd.COND, bd.NONE

SUPPLIERS = [
    "Shree Balaji Fasteners", "Sri Venkateshwara Castings", "Bharat Precision Tools", "Jai Hind Forgings",
    "Ganesh Industries", "Sai Polymers Pvt Ltd", "Rajesh Auto Components", "Annapurna Packaging",
    "Tirupati Steel Traders", "Om Sai Electricals", "Lakshmi Hydraulics", "Pragati Metal Works",
    "Deccan Gasket Industries", "Navbharat Wire Industries", "Mahalaxmi Bearings", "Konkan Rubber Products",
    "Malwa Engineering Works", "Vijay Pumps and Valves",
]
PRODUCTS = [
    "MS angles", "EN8 shafts", "CI castings", "HT bolts", "SS304 sheets", "PVC granules",
    "copper earthing strips", "transformer laminations", "forged flanges", "die-cast housings",
    "V-belts", "ball valves", "submersible pump parts", "LT panels", "cable glands",
    "corrugated boxes", "aluminium bus bars", "oil seals", "chain sprockets", "CNC turned pins",
]
UNITS = ["nos", "pcs", "kg", "MT", "sets"]
QTYS = [25, 40, 60, 75, 120, 150, 200, 240, 350, 400, 600, 800, 1200, 1500, 2500]
TIMES = [
    ("6 working days", "6 working days"), ("8-10 working days", "8-10 working days"),
    ("72 hours", "72 hours"), ("one month", "1 month"), ("45 days", "45 days"),
    ("two weeks", "2 weeks"), ("ten days", "10 days"), ("21 days", "21 days"),
    ("fifteen days", "15 days"), ("3 weeks", "3 weeks"), ("9 working days", "9 working days"),
    ("4 days", "4 days"), ("12-15 days", "12-15 days"), ("5 days", "5 days"),
    ("seven working days", "7 working days"), ("30 days", "30 days"),
]
UPDATE_TIMES = ["two working days", "24 hours", "three days", "this week"]
LEAD_TIMES = ["5-6 weeks", "30 to 40 days", "8 weeks", "three months"]
DATES = [
    "12th January 2027", "18/01/2027", "25-Jan-2027", "3 February 2027", "10th February 2027",
    "20 January 2027", "28/01/2027", "5-Feb-2027", "14 January 2027", "22nd January 2027",
    "8 February 2027", "16/02/2027", "30 December 2026", "6th January 2027",
]
CONDITIONS = {
    "Stock availability": dict(
        np=["stock position at our godown", "availability of stock at our warehouse"],
        cl=["the stock is received at our godown", "fresh stock is available at our warehouse"],
        aft=["the stock arrives at our godown"]),
    "Advance payment": dict(
        np=["release of the advance payment", "your advance remittance"],
        cl=["the advance reaches our account", "you release the advance payment"],
        aft=["the advance is credited to our account"]),
    "Customs clearance": dict(
        np=["customs examination at the port", "clearance of the bill of entry"],
        cl=["customs releases the container", "the consignment is cleared by customs"],
        aft=["the bill of entry is cleared"]),
    "Transport availability": dict(
        np=["truck availability", "the transporter's schedule"],
        cl=["the transporter confirms a vehicle", "a truck is available at our plant gate"],
        aft=["the transporter allots a vehicle"]),
    "Customer approval": dict(
        np=["your drawing approval", "sign-off on the sample from your side"],
        cl=["you sign off the drawing", "your team approves the sample"],
        aft=["your written approval is received"]),
    "Raw material supply": dict(
        np=["supply of raw material from our mill", "timely arrival of steel billets"],
        cl=["our vendor delivers the raw material", "the steel billets arrive at our plant"],
        aft=["the raw material reaches our factory"]),
    "Production capacity": dict(
        np=["machine loading on our shop floor", "our current production load"],
        cl=["our shop floor load permits", "a machine slot is free"],
        aft=["the earlier jobs are completed"]),
    "Weather": dict(
        np=["monsoon conditions", "weather on the transit route"],
        cl=["the heavy rains stop", "there is no flooding on the route"],
        aft=["the heavy rains subside"]),
    "Quality inspection": dict(
        np=["clearance from the third-party inspector", "approval of the inspection report"],
        cl=["the inspection team passes the lot", "the inspection report is cleared"],
        aft=["the inspection report is cleared"]),
}

FIRM_FRAMES = [
    "We are pleased to confirm that {qp} will be delivered at your plant within {t}.",
    "Kindly note that {qp} has been dispatched today and will reach you within {t}.",
    "Your consignment of {p} is ready and will be delivered on {d}. Kindly arrange to receive.",
    "We assure supply of {qp} within {t}. The invoice and e-way bill will accompany the goods.",
    "As per your PO, delivery of {qp} is confirmed on {d}.",
    "The vehicle is already allotted and {qp} will reach your gate within {t}.",
    "We guarantee that the {p} will be at your works by {d}.",
    "Final inspection is complete. The {p} will be delivered within {t}, with no further changes.",
    "Material has been handed over to the transporter and {qp} will reach you in {t}.",
    "We are glad to confirm delivery of the {p} within {t}, as committed.",
    "Your advance has been received with thanks. {qp} will be dispatched and delivered within {t}.",
    "The delivery date for the {p} is fixed as {d}. This is final.",
    "Goods are packed and you will receive {qp} within {t}.",
    "We have booked the truck for the {p} and delivery will be done by {d}.",
    "Delivery of {qp} will be completed within {t}. There are no pending issues from our side.",
    "This is to inform you that the {p} will be supplied by {d} without any delay.",
    "The consignment left our unit this morning and the {p} will be delivered within {t}.",
    "Customs formalities are completed and the {p} will reach your factory within {t}.",
    "We commit to deliver {qp} within {t} from the PO date.",
    "Your order of {p} will reach you on {d} without fail.",
    "{qp} will be delivered within {t}. Kindly keep your receiving team ready.",
    "Please be assured that we will supply the {p} within {t}.",
    "We have completed production of the {p}. Delivery will be made on {d}.",
    "We confirm the delivery of {qp} by {d}, and the price remains as per the PO.",
    "The lot has been cleared by our quality team and the {p} will be delivered within {t}.",
    "Dispatch of the {p} is arranged for {d} and we hold the delivery commitment.",
    "We shall deliver {qp} at your factory gate within {t}. Please acknowledge.",
    "Everything is ready at our end. The {p} will be delivered in {t}.",
    "Our team has loaded the vehicle and {qp} will be delivered on {d}.",
    "Supply of {qp} is confirmed. You will get the material in {t}.",
]
COND_FRAMES = [
    "We can deliver {qp} within {t}, {sub}.",
    "Delivery of the {p} is likely by {d}, {dep}.",
    "We hope to dispatch {qp} within {t} provided {cl}.",
    "Kindly note that delivery within {t} will be possible only if {cl}.",
    "We will try to supply the {p} by {d}, {sub}.",
    "ETA for {qp} is {d}, {dep}.",
    "Tentatively, {qp} will reach you within {t}, {sub}.",
    "Once {cl}, we will dispatch the {p} and it will reach in about {t}.",
    "We may be able to deliver by {d} if {cl}.",
    "Our estimate for delivery of the {p} is {t}, which depends on {np}.",
    "We should be able to send {qp} within {t}, {dep}.",
    "Delivery by {d} is possible, but not guaranteed as it depends on {np}.",
    "We can commit to {t} for {qp} only after {aft}.",
    "The {p} are expected to reach you within {t}, assuming {cl}.",
    "We are targeting {d} for delivery of {qp}, {sub}.",
    "As soon as {cl}, we will deliver the {p}.",
    "If {cl}, we will deliver {qp} within {t}.",
    "Delivery of the {p} within {t} is likely, though it is {sub}.",
    "We are hopeful of delivering the {p} by {d}, {dep}.",
    "Please note that delivery of {qp} in {t} cannot be guaranteed; it depends on {np}.",
    "We will do our best to deliver within {t}, provided {cl}.",
    "Material will be delivered by {d} only if {cl}.",
    "Our schedule shows {t} for {qp}, but this can change {dep}.",
    "There is a possibility of delivering {qp} within {t}, {sub}.",
    "We can dispatch the {p} within {t} after {aft}.",
    "Delivery in about {t} looks possible, {sub}.",
    "We plan to complete supply of {qp} by {d}, although this is {sub}.",
    "The delivery period for the {p} is around {t}, assuming {cl}.",
    "We would be able to deliver {qp} within {t} if {cl}.",
    "Our commitment of {t} holds good only {sub}.",
]
NONE_FRAMES = [
    "We are checking the schedule for {qp} and will revert shortly.",
    "Kindly note that we cannot confirm the delivery date of the {p} right now.",
    "Your PO for {qp} has been forwarded to our planning team. Details will be shared soon.",
    "The delivery date for the {p} is not yet finalised.",
    "We will inform you of the dispatch plan after our review meeting.",
    "Our usual lead time for {p} is {lt}. The specific date will be informed later.",
    "Please send the revised drawing for the {p} so that we can check feasibility.",
    "We are unable to give any delivery commitment for {qp} at present.",
    "There is no update on the {p} order today. We will get back to you.",
    "We regret that we cannot supply {qp} this month.",
    "The order for {qp} is under process.",
    "We will update you on the delivery status of the {p} within {tu}.",
    "The {p} are currently out of stock and the next availability date is not known.",
    "Kindly confirm the required quantity of {p}; the timeline will be discussed after that.",
    "Dispatch of {qp} is on hold. We will let you know when it resumes.",
    "Our sales manager will call you regarding the delivery of the {p}.",
    "We have received your reminder and are following up internally on {qp}.",
    "At this stage we cannot say when {qp} will be ready.",
    "The transporter has not allotted any vehicle yet, so we cannot say anything about the delivery of the {p}.",
    "The delivery timeline for {p} is generally {lt}. Please send an enquiry for your quantity.",
    "We have stopped taking new orders for the {p} for now.",
    "Thank you for your PO for {qp}. We are reviewing it and will revert.",
    "The delivery details of {qp} will be communicated in a separate email.",
    "We will confirm the delivery date for the {p} after checking with our vendor.",
    "Our plant is closed for annual maintenance. Orders for {p} will be taken up after reopening.",
    "We cannot promise delivery within {t} for {qp}.",
    "Noted your request for urgent delivery of the {p}. We are not able to comment right now.",
    "The material for {qp} is still under testing; the timeline will be known after the lab report.",
    "We are in discussion with the management on the {p} order and no decision has been taken.",
    "Please let us know the delivery address for {qp}; we will then look at the planning.",
]
# Negated delivery statements ("will not deliver", "won't get delivery"): NOT a promise -> No Commitment.
# Added after a user typed "You won't get delivery by 26 December 2026" into the live app and both
# classical models called it Firm. Kept separate so the class balance stays roughly even (6 messages per frame).
NEG_NONE_FRAMES = [
    "We will not be able to deliver {qp} by {d}.",
    "You will not get delivery of the {p} within {t}.",
    "We won't be able to dispatch {qp} within {t}.",
    "Delivery of the {p} will not be possible by {d}.",
    "Sorry, the {p} will not be delivered within {t}.",
    "We cannot deliver {qp} by {d} and will not be able to ship before that.",
    "You won't get delivery of {qp} by {d}.",
    "Supply of the {p} is not possible within {t}.",
]

NEUTRAL = [
    "Kindly acknowledge receipt of this mail.", "Please find the PO reference {po} for your records.",
    "Kindly do the needful at your end.", "Hope this mail finds you well.",
    "Our office will remain closed on account of the festival holiday.",
    "Thanks for your continued support.", "Reference: {po}.", "Please feel free to call our office if required.",
]
PRICE = [
    "Please note that the rate has been revised by {pct}% due to the increase in raw material cost.",
    "The revised price list is attached; rates have gone up by {pct}% from next month.",
    "A price increase of {pct}% is applicable from the next order.",
]
QUALITY = [
    "A few pieces in the last shipment were found with dimensional variation; we are checking the matter.",
    "The earlier lot had a minor rust issue which we are looking into.",
    "The packing damage reported in the previous consignment is being reviewed with the transporter.",
]
GREETINGS = ["Dear Sir,", "Dear Sir/Madam,", "Respected Sir,", "Good afternoon,", "Dear Team,", "Dear Purchase Team,", "Greetings,", ""]
CLOSINGS = ["Thanking you,", "With regards,", "Warm regards,", "Yours faithfully,", "Regards,"]


def fill_frame(frame: str, label: str):
    prod = rng.choice(PRODUCTS)
    n = rng.choice(QTYS)
    unit = rng.choice(UNITS)
    qp = f"{n:,} {unit} of {prod}"
    qty_gold = f"{n:,} {unit}"
    t_text, t_canon = rng.choice(TIMES)
    date = rng.choice(DATES)
    cat = rng.choice(list(CONDITIONS)) if label == COND else None
    c = CONDITIONS[cat] if cat else None
    slots = dict(qp=qp, p=prod, t=t_text, d=date, tu=rng.choice(UPDATE_TIMES), lt=rng.choice(LEAD_TIMES))
    if c:
        np_ = rng.choice(c["np"])
        slots.update(sub=f"subject to {np_}", dep=f"depending on {np_}", np=np_,
                     cl=rng.choice(c["cl"]), aft=rng.choice(c["aft"]))
    text = frame.format(**slots)
    uses = lambda s: "{" + s + "}" in frame  # noqa: E731
    meta = dict(
        product=prod if (uses("p") or uses("qp")) else "Not specified",
        quantity=qty_gold if uses("qp") else "Not specified",
        delivery_timeline=t_canon if (uses("t") and label != NONE) else "Not specified",
        delivery_date=date if (uses("d") and label != NONE) else "Not specified",
        condition=cat if cat else "None",
    )
    return text, meta


def wrap(core: str, supplier: str):
    parts, pf, qf = [], 0, 0
    g = rng.choice(GREETINGS)
    if g:
        parts.append(g)
    r = rng.random()
    po = f"PO-{rng.randint(10000, 99999)}"
    before = after = None
    if r < 0.45:
        after = rng.choice(NEUTRAL).format(po=po)
    elif r < 0.60:
        before = rng.choice(NEUTRAL).format(po=po)
    elif r < 0.72:
        after = rng.choice(PRICE).format(pct=rng.choice([2, 3, 4, 5, 6, 8])); pf = 1
    elif r < 0.84:
        after = rng.choice(QUALITY); qf = 1
    if before:
        parts.append(before)
    parts.append(core)
    if after:
        parts.append(after)
    if rng.random() < 0.75:
        parts.append(f"{rng.choice(CLOSINGS)} {supplier}")
    return " ".join(parts), pf, qf


def make_v2(seen: set[str], per_frame: int = 11):
    rows, gid = [], 0
    for label, frames, tag in [(FIRM, FIRM_FRAMES, "IF"), (COND, COND_FRAMES, "IC"), (NONE, NONE_FRAMES, "IN"),
                               (NONE, NEG_NONE_FRAMES, "IX")]:
        n_fr = len(frames)
        pf_count = 6 if tag == "IX" else per_frame
        order = list(range(n_fr))
        rng.shuffle(order)
        n_test = n_val = round(n_fr * 0.15)
        split_of = {fi: ("test" if k < n_test else "val" if k < n_test + n_val else "train") for k, fi in enumerate(order)}
        for fi, frame in enumerate(frames):
            gid += 1
            made = attempts = 0
            while made < pf_count and attempts < 800:
                attempts += 1
                supplier = rng.choice(SUPPLIERS)
                core, meta = fill_frame(frame, label)
                text, pf, qf = wrap(core, supplier)
                if text in seen:
                    continue
                seen.add(text)
                made += 1
                rows.append(dict(
                    supplier_name=supplier, received_date=bd.random_date(), message=text,
                    delivery_timeline=meta["delivery_timeline"], delivery_date=meta["delivery_date"],
                    quantity=meta["quantity"], product=meta["product"], commitment_status=label,
                    condition=meta["condition"], evidence=core, recommended_action=bd.ACTIONS[label],
                    price_change_flag=pf, quality_issue_flag=qf, template_group=f"{tag}{fi + 1:03d}",
                    split=split_of[fi], annotation_source="synthetic-by-construction (v2, Indian context)"))
    return rows


def main():
    v1 = bd.make_main()                       # identical to the original 500 rows (same seed)
    v1_path = OUT / "supplier_messages_v1.csv"
    cur = OUT / "supplier_messages.csv"
    if not v1_path.exists() and cur.exists():
        shutil.copy(cur, v1_path)             # archive the original once
    seen = {r["message"] for r in v1}
    # never reuse a hand-written message
    for f in ("challenge_set.csv", "indian_test_set.csv"):
        p = OUT / f
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                seen |= {r["message"] for r in csv.DictReader(fh)}
    v2 = make_v2(seen)
    allrows = v1 + v2
    rng.shuffle(v2)
    for i, r in enumerate(v2, len(v1) + 1):
        r["message_id"] = f"PG{i:04d}"
    allrows = v1 + v2
    bd.write(cur, allrows)
    sample = rng.sample(allrows, 60)
    with open(OUT / "review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "message", "label_by_construction", "reviewer_label", "agree_yes_no", "comment"])
        for r in sample:
            w.writerow([r["message_id"], r["message"], r["commitment_status"], "", "", ""])
    print("total:", len(allrows), "| v1:", len(v1), "| v2:", len(v2))
    print("class:", Counter(r["commitment_status"] for r in allrows))
    print("split:", Counter(r["split"] for r in allrows))
    print("split x class:", sorted(Counter((r["split"], r["commitment_status"]) for r in allrows).items()))
    print("template groups:", len({r["template_group"] for r in allrows}))


if __name__ == "__main__":
    main()
