"""Build the independently written Indian-English test set (data/indian_test_set.csv).

IMPORTANT - what this set is and is not
  * 120 messages (40 per class) written one by one (NOT from templates) in Indian business English:
    no Hinglish. Wording, formats and situations differ from the training templates on purpose.
  * They are SYNTHETIC / AUTHOR-WRITTEN, not real supplier emails. Do not call them "real data".
  * Labels follow data/LABELLING_GUIDE.md and were assigned by ONE annotator (the author).
    The column `second_annotator_label` is empty on purpose: two teammates should fill it in
    independently, then compute Cohen's kappa (see data/INDIAN_TEST_SET_CARD.md).
  * This set is NEVER used for training, validation or model selection, and the rules were
    NOT adjusted after looking at it (see the card for the exact order of events).

Run from the project root:   python data/build_indian_test_set.py
"""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "indian_test_set.csv"
NS = "Not specified"
F, C, N = "Firm", "Conditional", "No Commitment"
ACTIONS = {
    F: "Record the promised timeline and monitor delivery against it.",
    C: "Request clarification about the condition and ask for a confirmed delivery date.",
    N: "Follow up with the supplier for a confirmed delivery date.",
}

# (message, label, condition, delivery_timeline, delivery_date, evidence, flags)   flags: P = price change, Q = quality issue
ROWS = [
    # ------------------------------------------------------------------ FIRM
    ("Dear Sir, Greetings from Shree Balaji Fasteners. We confirm that your order of 5,000 hex bolts will be delivered at your Chakan plant within 6 working days.",
     F, "None", "6 working days", NS, "We confirm that your order of 5,000 hex bolts will be delivered at your Chakan plant within 6 working days.", ""),
    ("Material has been dispatched today via Gati Express, LR No. 88213. It will reach your Pune warehouse in 3 days.",
     F, "None", "3 days", NS, "It will reach your Pune warehouse in 3 days.", ""),
    ("Sir, delivery of the 12 boxes of CNC inserts is fixed for 18th January 2027. Kindly arrange to receive.",
     F, "None", NS, "18th January 2027", "delivery of the 12 boxes of CNC inserts is fixed for 18th January 2027.", ""),
    ("Hi team, motors are packed and the truck leaves tomorrow morning. You will get them on 22/01/2027 for sure.",
     F, "None", NS, "22/01/2027", "You will get them on 22/01/2027 for sure.", ""),
    ("We guarantee supply of the castings by 5 February 2027. There will be no further delay from our side.",
     F, "None", NS, "5 February 2027", "We guarantee supply of the castings by 5 February 2027.", ""),
    ("Dear Purchase Team, please note that the unit price of M20 nuts has been revised by 2.5% from next month. Delivery of the current order remains confirmed within 10 days from the PO date.",
     F, "None", "10 days", NS, "Delivery of the current order remains confirmed within 10 days from the PO date.", "P"),
    ("PO 4500123871: goods will be delivered on 14-Jan-2027 without fail.",
     F, "None", NS, "14-Jan-2027", "goods will be delivered on 14-Jan-2027 without fail.", ""),
    ("Good morning. The consignment left our Ludhiana unit last night and will be at your gate within 2 days. Please keep the unloading team ready.",
     F, "None", "2 days", NS, "will be at your gate within 2 days.", ""),
    ("We have completed final inspection and the lot is cleared. We assure delivery by 13 January 2027.",
     F, "None", NS, "13 January 2027", "We assure delivery by 13 January 2027.", ""),
    ("Dear Sir, as discussed, we shall deliver the entire quantity within 7 days of this email. This is final.",
     F, "None", "7 days", NS, "we shall deliver the entire quantity within 7 days of this email.", ""),
    ("Your valves will be delivered to the Manesar plant on 3rd February 2027. Our vehicle is already allotted.",
     F, "None", NS, "3rd February 2027", "Your valves will be delivered to the Manesar plant on 3rd February 2027.", ""),
    ("Order is ready and the truck is loading right now. It will be at your dock within 24 hours.",
     F, "None", "24 hours", NS, "It will be at your dock within 24 hours.", ""),
    ("We are glad to inform you that all 300 pump housings will be supplied within 12 days. Kindly acknowledge.",
     F, "None", "12 days", NS, "all 300 pump housings will be supplied within 12 days.", ""),
    ("Delivery of your order is committed for 25 January 2027. Invoice and e-way bill will accompany the goods.",
     F, "None", NS, "25 January 2027", "Delivery of your order is committed for 25 January 2027.", ""),
    ("Dear Team, we have received your advance payment. The goods will be delivered in 5 working days.",
     F, "None", "5 working days", NS, "The goods will be delivered in 5 working days.", ""),
    ("Stock is available with us and the order will be delivered in 3 days.",
     F, "None", "3 days", NS, "the order will be delivered in 3 days.", ""),
    ("Please be informed that your bearings have reached Mundra port and customs clearance is completed. They will be delivered to your works by 16 January 2027.",
     F, "None", NS, "16 January 2027", "They will be delivered to your works by 16 January 2027.", ""),
    ("As per our commitment, the lot of 2,000 pieces will arrive on 11 January 2027.",
     F, "None", NS, "11 January 2027", "the lot of 2,000 pieces will arrive on 11 January 2027.", ""),
    ("No conditions attached from our side. The material will reach you in 9 days.",
     F, "None", "9 days", NS, "The material will reach you in 9 days.", ""),
    ("Sir, kindly note that the quality issue in the earlier lot has been rectified. The replacement lot will be delivered within 8 days.",
     F, "None", "8 days", NS, "The replacement lot will be delivered within 8 days.", "Q"),
    ("We will not delay this order. Delivery will be made by 30 January 2027.",
     F, "None", NS, "30 January 2027", "Delivery will be made by 30 January 2027.", ""),
    ("Order dispatched. LR 5531. Will reach day after tomorrow.",
     F, "None", NS, NS, "Order dispatched. LR 5531.", ""),
    ("Hello, this is to confirm that delivery will be completed in 10 working days. The price remains the same as quoted.",
     F, "None", "10 working days", NS, "this is to confirm that delivery will be completed in 10 working days.", ""),
    ("Your order is scheduled for delivery on 6 February 2027. Our team has already booked the transport.",
     F, "None", NS, "6 February 2027", "Your order is scheduled for delivery on 6 February 2027.", ""),
    ("We shall supply the material at your Hosur factory within 15 days from today. You have our assurance.",
     F, "None", "15 days", NS, "We shall supply the material at your Hosur factory within 15 days from today.", ""),
    ("Dear Sir, we guarantee delivery within 2 weeks. Please also note that the GST rate on this item is now 18%.",
     F, "None", "2 weeks", NS, "we guarantee delivery within 2 weeks.", ""),
    ("Goods ex-works Rajkot are ready. Pickup and delivery to you will be completed by 28 January 2027.",
     F, "None", NS, "28 January 2027", "Pickup and delivery to you will be completed by 28 January 2027.", ""),
    ("The shipment cleared customs today and is on the way. It will be delivered at your gate in 2 days.",
     F, "None", "2 days", NS, "It will be delivered at your gate in 2 days.", ""),
    ("Greetings. Delivery is confirmed for 8 January 2027. Kindly arrange unloading at gate no. 2.",
     F, "None", NS, "8 January 2027", "Delivery is confirmed for 8 January 2027.", ""),
    ("We assure you that the 40 transformers will be delivered at site within 21 days. The installation team will follow.",
     F, "None", "21 days", NS, "the 40 transformers will be delivered at site within 21 days.", ""),
    ("Our vehicle will deliver the material on 19-01-2027. Driver will call you before arrival.",
     F, "None", NS, "19-01-2027", "Our vehicle will deliver the material on 19-01-2027.", ""),
    ("Order number 7781 is packed, invoiced and handed over to the transporter. It will reach you in 4 days.",
     F, "None", "4 days", NS, "It will reach you in 4 days.", ""),
    ("Dear Mr. Sharma, we confirm delivery of 150 kg copper wire within 5 days. Price is unchanged.",
     F, "None", "5 days", NS, "we confirm delivery of 150 kg copper wire within 5 days.", ""),
    ("Finished goods will be delivered on 12 February 2027. This date is final and has been approved by our plant head.",
     F, "None", NS, "12 February 2027", "Finished goods will be delivered on 12 February 2027.", ""),
    ("I am pleased to share that the shipment is confirmed to arrive at your Noida warehouse by 20th January 2027.",
     F, "None", NS, "20th January 2027", "the shipment is confirmed to arrive at your Noida warehouse by 20th January 2027.", ""),
    ("Please be assured, we will deliver the castings by 4 February 2027, and the porosity problem seen earlier has been corrected.",
     F, "None", NS, "4 February 2027", "we will deliver the castings by 4 February 2027", "Q"),
    ("Material is ready and will be delivered within 3 working days. The 3% price increase informed earlier applies.",
     F, "None", "3 working days", NS, "Material is ready and will be delivered within 3 working days.", "P"),
    ("We hereby confirm supply within 14 days from the PO date.",
     F, "None", "14 days", NS, "We hereby confirm supply within 14 days from the PO date.", ""),
    ("The consignment left the factory this afternoon and will be at your end in 36 hours.",
     F, "None", "36 hours", NS, "will be at your end in 36 hours.", ""),
    ("Sir, the committed delivery date for PO 3320 is 15 January 2027. Material is under final packing now.",
     F, "None", NS, "15 January 2027", "the committed delivery date for PO 3320 is 15 January 2027.", ""),

    # ----------------------------------------------------------- CONDITIONAL
    ("Dear Sir, we expect to deliver the order in 10 days, subject to availability of steel coils from our mill.",
     C, "Raw material supply", "10 days", NS, "we expect to deliver the order in 10 days, subject to availability of steel coils from our mill.", ""),
    ("We will dispatch by 20 January 2027 provided the advance payment reaches us by 12 January.",
     C, "Advance payment", NS, "20 January 2027", "We will dispatch by 20 January 2027 provided the advance payment reaches us by 12 January.", ""),
    ("Delivery should be done by 25th January 2027 if there is no truck strike on the Mumbai-Pune highway.",
     C, "Transport availability", NS, "25th January 2027", "Delivery should be done by 25th January 2027 if there is no truck strike on the Mumbai-Pune highway.", ""),
    ("Kindly note we can supply in 3 weeks, only after your approval of the revised drawing.",
     C, "Customer approval", "3 weeks", NS, "we can supply in 3 weeks, only after your approval of the revised drawing.", ""),
    ("ETA for the consignment at your plant is 18 January 2027. It depends on customs clearance at Nhava Sheva.",
     C, "Customs clearance", NS, "18 January 2027", "ETA for the consignment at your plant is 18 January 2027. It depends on customs clearance at Nhava Sheva.", ""),
    ("We are trying to deliver within 8 days. Monsoon rains in Gujarat may delay the loading.",
     C, "Weather", "8 days", NS, "We are trying to deliver within 8 days. Monsoon rains in Gujarat may delay the loading.", ""),
    ("Tentatively, the goods will reach your Hosur plant in 12 days. This is not guaranteed as our plant is running at full capacity.",
     C, "Production capacity", "12 days", NS, "Tentatively, the goods will reach your Hosur plant in 12 days.", ""),
    ("Delivery in 5 days is possible if the stock of M12 studs gets cleared from our Delhi godown.",
     C, "Stock availability", "5 days", NS, "Delivery in 5 days is possible if the stock of M12 studs gets cleared from our Delhi godown.", ""),
    ("We hope to dispatch by 30 January 2027, subject to quality inspection clearance by your team.",
     C, "Quality inspection", NS, "30 January 2027", "We hope to dispatch by 30 January 2027, subject to quality inspection clearance by your team.", ""),
    ("Your order will likely reach you within 14 days, depending on lorry availability.",
     C, "Transport availability", "14 days", NS, "Your order will likely reach you within 14 days, depending on lorry availability.", ""),
    ("We may be able to deliver in 6 days once the raw material arrives from Jamshedpur.",
     C, "Raw material supply", "6 days", NS, "We may be able to deliver in 6 days once the raw material arrives from Jamshedpur.", ""),
    ("Material will be delivered on 9 February 2027, unless there is a delay in customs.",
     C, "Customs clearance", NS, "9 February 2027", "Material will be delivered on 9 February 2027, unless there is a delay in customs.", ""),
    ("We can commit to 10-12 days only if you release the PO this week.",
     C, "Customer approval", "10-12 days", NS, "We can commit to 10-12 days only if you release the PO this week.", ""),
    ("Please note that delivery in 2 weeks is not guaranteed; it all depends on fog conditions in north India.",
     C, "Weather", "2 weeks", NS, "delivery in 2 weeks is not guaranteed; it all depends on fog conditions in north India.", ""),
    ("Subject to stock availability, we will supply 500 pcs within 4 days.",
     C, "Stock availability", "4 days", NS, "Subject to stock availability, we will supply 500 pcs within 4 days.", ""),
    ("Dear Team, your valves are expected at site around 24 January 2027, assuming the transporter confirms a vehicle.",
     C, "Transport availability", NS, "24 January 2027", "your valves are expected at site around 24 January 2027, assuming the transporter confirms a vehicle.", ""),
    ("We shall try to deliver by 3 February 2027. Our CNC machine is under repair so capacity is limited.",
     C, "Production capacity", NS, "3 February 2027", "We shall try to deliver by 3 February 2027.", ""),
    ("Dispatch is planned within 7 days, depending on the outcome of the third-party inspection.",
     C, "Quality inspection", "7 days", NS, "Dispatch is planned within 7 days, depending on the outcome of the third-party inspection.", ""),
    ("We can deliver in 20 days provided you send the signed drawing approval.",
     C, "Customer approval", "20 days", NS, "We can deliver in 20 days provided you send the signed drawing approval.", ""),
    ("Goods will reach you within 9 days if the container is released by customs at JNPT on time.",
     C, "Customs clearance", "9 days", NS, "Goods will reach you within 9 days if the container is released by customs at JNPT on time.", ""),
    ("Our expected delivery is 22 January 2027, though it could slip if the supplier of forgings is late.",
     C, "Raw material supply", NS, "22 January 2027", "Our expected delivery is 22 January 2027, though it could slip if the supplier of forgings is late.", ""),
    ("Delivery is likely within 5 working days, subject to a vehicle being available at Pimpri.",
     C, "Transport availability", "5 working days", NS, "Delivery is likely within 5 working days, subject to a vehicle being available at Pimpri.", ""),
    ("As soon as the stock arrives, we will deliver your order.",
     C, "Stock availability", NS, NS, "As soon as the stock arrives, we will deliver your order.", ""),
    ("We will deliver by 17 January 2027 only if the 30% advance is received by 10 January.",
     C, "Advance payment", NS, "17 January 2027", "We will deliver by 17 January 2027 only if the 30% advance is received by 10 January.", ""),
    ("Approximately 15 days are required for delivery, provided our furnace is not overloaded with other orders.",
     C, "Production capacity", "15 days", NS, "Approximately 15 days are required for delivery, provided our furnace is not overloaded with other orders.", ""),
    ("We cannot guarantee delivery within 7 days unless the stock of aluminium ingots arrives.",
     C, "Raw material supply", "7 days", NS, "We cannot guarantee delivery within 7 days unless the stock of aluminium ingots arrives.", ""),
    ("We plan to ship by 28 January 2027, weather permitting, as the river barge does not move during heavy rain.",
     C, "Weather", NS, "28 January 2027", "We plan to ship by 28 January 2027, weather permitting", ""),
    ("Your consignment may be delivered within 10 days, depending on how soon the transporter gets a truck for Sriperumbudur.",
     C, "Transport availability", "10 days", NS, "Your consignment may be delivered within 10 days, depending on how soon the transporter gets a truck for Sriperumbudur.", ""),
    ("Once the inspection report is cleared, we will deliver in 3 days.",
     C, "Quality inspection", "3 days", NS, "Once the inspection report is cleared, we will deliver in 3 days.", ""),
    ("Delivery is possible by 12 February 2027 if you can approve the sample by next week.",
     C, "Customer approval", NS, "12 February 2027", "Delivery is possible by 12 February 2027 if you can approve the sample by next week.", ""),
    ("We hope to complete delivery in 3 weeks. It depends on the imported bearings which are stuck at Chennai port for customs examination.",
     C, "Customs clearance", "3 weeks", NS, "We hope to complete delivery in 3 weeks.", ""),
    ("Our estimate is 6 working days, assuming enough labourers are available after the Diwali break.",
     C, "Production capacity", "6 working days", NS, "Our estimate is 6 working days, assuming enough labourers are available after the Diwali break.", ""),
    ("Kindly note the dispatch date of 8 February 2027 holds only if the stock of nylon granules is replenished by then.",
     C, "Raw material supply", NS, "8 February 2027", "the dispatch date of 8 February 2027 holds only if the stock of nylon granules is replenished by then.", ""),
    ("I think we can deliver in about 10 days. Let us see if the material comes on time from our vendor.",
     C, "Raw material supply", "10 days", NS, "I think we can deliver in about 10 days.", ""),
    ("We may deliver on 1 February 2027, depending on availability of the quality inspector from your side.",
     C, "Quality inspection", NS, "1 February 2027", "We may deliver on 1 February 2027, depending on availability of the quality inspector from your side.", ""),
    ("If your side releases the pending payment, we will dispatch in 2 days.",
     C, "Advance payment", "2 days", NS, "If your side releases the pending payment, we will dispatch in 2 days.", ""),
    ("Delivery by 16-01-2027 is possible, provided no further changes are asked in the specification.",
     C, "Customer approval", NS, "16-01-2027", "Delivery by 16-01-2027 is possible, provided no further changes are asked in the specification.", ""),
    ("Will try to send by Friday. Depends on truck.",
     C, "Transport availability", NS, NS, "Will try to send by Friday. Depends on truck.", ""),
    ("Dear Sir, we can ship 800 kg of resin in 9 days, provided the quality team clears the sample batch first.",
     C, "Quality inspection", "9 days", NS, "we can ship 800 kg of resin in 9 days, provided the quality team clears the sample batch first.", ""),
    ("Production slot may be available for your order, so delivery by 10 February 2027 is possible if our other jobs finish as planned.",
     C, "Production capacity", NS, "10 February 2027", "delivery by 10 February 2027 is possible if our other jobs finish as planned.", ""),

    # ------------------------------------------------------------ NO COMMITMENT
    ("Dear Sir, we are still checking with our production team and will revert on the delivery date soon.",
     N, "None", NS, NS, "we are still checking with our production team and will revert on the delivery date soon.", ""),
    ("Sorry, we are unable to confirm the delivery date for now.",
     N, "None", NS, NS, "we are unable to confirm the delivery date for now.", ""),
    ("Delivery of your order is postponed. The new date is yet to be decided.",
     N, "None", NS, NS, "Delivery of your order is postponed. The new date is yet to be decided.", ""),
    ("Our standard lead time for this item is 8 to 10 weeks. Kindly plan accordingly.",
     N, "None", NS, NS, "Our standard lead time for this item is 8 to 10 weeks.", ""),
    ("Please share the revised drawing so that we can look at the schedule.",
     N, "None", NS, NS, "Please share the revised drawing so that we can look at the schedule.", ""),
    ("We will share the dispatch schedule by tomorrow evening.",
     N, "None", NS, NS, "We will share the dispatch schedule by tomorrow evening.", ""),
    ("Sir, there is no update on your order at present. We will inform you as soon as we get clarity.",
     N, "None", NS, NS, "there is no update on your order at present.", ""),
    ("Due to a machine breakdown, we cannot say when the order will be ready.",
     N, "None", NS, NS, "we cannot say when the order will be ready.", ""),
    ("Kindly let us know the quantity you need first. Only then can we think about timelines.",
     N, "None", NS, NS, "Kindly let us know the quantity you need first.", ""),
    ("The price of the item has gone up by 6% from this month. Kindly confirm that you are ok with the revised rate.",
     N, "None", NS, NS, "Kindly confirm that you are ok with the revised rate.", "P"),
    ("We received your PO number 55421 and have forwarded it to the planning department.",
     N, "None", NS, NS, "We received your PO number 55421 and have forwarded it to the planning department.", ""),
    ("Delivery cannot be confirmed at this stage. Our team will get back to you next week.",
     N, "None", NS, NS, "Delivery cannot be confirmed at this stage.", ""),
    ("We regret to inform you that we are not able to take this order.",
     N, "None", NS, NS, "we are not able to take this order.", ""),
    ("Thanks for the reminder. Will check with the plant and let you know.",
     N, "None", NS, NS, "Will check with the plant and let you know.", ""),
    ("Currently the material is not available. The date of availability is not known.",
     N, "None", NS, NS, "The date of availability is not known.", ""),
    ("Dear Team, we have noted your complaint about the rusted flanges in the last lot. We are investigating and will get back to you.",
     N, "None", NS, NS, "We are investigating and will get back to you.", "Q"),
    ("Our typical delivery time is around 4 weeks for orders of this size.",
     N, "None", NS, NS, "Our typical delivery time is around 4 weeks for orders of this size.", ""),
    ("The dispatch date is yet to be finalised by management. We will keep you posted.",
     N, "None", NS, NS, "The dispatch date is yet to be finalised by management.", ""),
    ("Hi, can you tell me the exact specification for the gear blanks? I cannot give any delivery date before that.",
     N, "None", NS, NS, "I cannot give any delivery date before that.", ""),
    ("We have asked the transporter for a vehicle. Will update you once we have some information.",
     N, "None", NS, NS, "Will update you once we have some information.", ""),
    ("The shipment is stuck at the port and nobody can tell when it will be released.",
     N, "None", NS, NS, "nobody can tell when it will be released.", ""),
    ("Sorry for the delay in reply. Delivery details will be shared in a separate mail.",
     N, "None", NS, NS, "Delivery details will be shared in a separate mail.", ""),
    ("We are working on your order but cannot commit to any date right now.",
     N, "None", NS, NS, "cannot commit to any date right now.", ""),
    ("Sir, we need more time. Please do not expect any delivery this month.",
     N, "None", NS, NS, "Please do not expect any delivery this month.", ""),
    ("Dear Sir, kindly note we are on annual shutdown from 25 December to 5 January. Orders will be taken up after we reopen.",
     N, "None", NS, NS, "Orders will be taken up after we reopen.", ""),
    ("Your order is under process.",
     N, "None", NS, NS, "Your order is under process.", ""),
    ("At the moment we have no clarity from our vendor, so I cannot tell you anything on timelines.",
     N, "None", NS, NS, "I cannot tell you anything on timelines.", ""),
    ("We will need a price increase of 5% to continue this order. Delivery planning will be done after you confirm.",
     N, "None", NS, NS, "Delivery planning will be done after you confirm.", "P"),
    ("The delivery date will be intimated after receiving the advance.",
     N, "None", NS, NS, "The delivery date will be intimated after receiving the advance.", ""),
    ("I am out of office till 10 January. For urgent delivery matters, please contact our sales manager.",
     N, "None", NS, NS, "For urgent delivery matters, please contact our sales manager.", ""),
    ("We have stopped production of this model. Kindly suggest an alternative part number.",
     N, "None", NS, NS, "We have stopped production of this model.", ""),
    ("The factory is closed because of the local transporters' strike. We will let you know when work restarts.",
     N, "None", NS, NS, "We will let you know when work restarts.", ""),
    ("Tracking details will be shared shortly.",
     N, "None", NS, NS, "Tracking details will be shared shortly.", ""),
    ("Material is still in testing. We can only tell the timeline after the lab report.",
     N, "None", NS, NS, "We can only tell the timeline after the lab report.", ""),
    ("Please advise whether you want partial or full supply. Once you decide we will see what is possible.",
     N, "None", NS, NS, "Please advise whether you want partial or full supply.", ""),
    ("We are unable to supply this quantity from our side.",
     N, "None", NS, NS, "We are unable to supply this quantity from our side.", ""),
    ("The delivery timeline for custom-built dies is generally 90 days. A specific date for your order has not yet been allotted.",
     N, "None", NS, NS, "A specific date for your order has not yet been allotted.", ""),
    ("Dear Sir, the order is being reviewed by the planning team. No decision yet.",
     N, "None", NS, NS, "No decision yet.", ""),
    ("Noted your request for early delivery. Not possible to comment now.",
     N, "None", NS, NS, "Not possible to comment now.", ""),
    ("The consignment is delayed. We will inform you of the revised schedule once we get it from the courier.",
     N, "None", NS, NS, "The consignment is delayed.", ""),
]

COLUMNS = ["message_id", "supplier_name", "received_date", "message", "delivery_timeline", "delivery_date",
           "quantity", "product", "commitment_status", "condition", "evidence", "recommended_action",
           "price_change_flag", "quality_issue_flag", "template_group", "split", "annotation_source",
           "second_annotator_label"]


def main():
    rows = []
    for i, (msg, lab, cond, tl, date, ev, flags) in enumerate(ROWS, 1):
        assert ev in msg, f"evidence not in message #{i}: {ev!r}"
        if tl != NS:
            assert tl in msg, f"timeline not in message #{i}: {tl!r}"
        if date != NS:
            assert date in msg, f"date not in message #{i}: {date!r}"
        assert (cond == "None") == (lab != C), f"condition/label mismatch #{i}"
        rows.append(dict(
            message_id=f"IN{i:03d}", supplier_name="Indian test sample", received_date="",
            message=msg, delivery_timeline=tl, delivery_date=date, quantity="", product="",
            commitment_status=lab, condition=cond, evidence=ev, recommended_action=ACTIONS[lab],
            price_change_flag=int("P" in flags), quality_issue_flag=int("Q" in flags),
            template_group=f"IN{i:03d}", split="indian",
            annotation_source="author-written, single annotator", second_annotator_label=""))
    assert len({r["message"] for r in rows}) == len(rows), "duplicate messages"
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    # blind sheet for teammates: contains NO author label
    with open(OUT.with_name("indian_test_set_for_annotators.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["message_id", "message", "your_label (Firm / Conditional / No Commitment)", "comment"])
        for r in rows:
            w.writerow([r["message_id"], r["message"], "", ""])
    from collections import Counter
    print(f"wrote {OUT.name}: {len(rows)} rows", dict(Counter(r["commitment_status"] for r in rows)))


if __name__ == "__main__":
    main()
