"""Schemas, regional values and prompt rendering for the structured-intake adapter (see build_intake.py).

Every field is an enum, an enum list, an integer or a boolean, so every label can be checked exactly. Four schemas
are used for training; `transport_request` is held out and appears only in the test set.
"""
import json
import random

REGION = {  # towns and crops per language; English rows draw from the Yoruba or Swahili region
    "yo": {"towns": ["Ibadan", "Ogbomoso", "Abeokuta", "Oyo", "Osogbo", "Ilorin", "Akure", "Ile-Ife", "Ijebu-Ode", "Ondo"],
           "crops": ["cassava", "maize", "yam", "cowpea", "tomato", "cocoa", "rice", "pepper"], "currency": "naira",
           "price": (500, 60000)},
    "sw": {"towns": ["Machakos", "Kisumu", "Nakuru", "Embu", "Meru", "Eldoret", "Kitui", "Arusha", "Morogoro", "Dodoma"],
           "crops": ["maize", "beans", "cassava", "sorghum", "tomato", "sweet_potato", "rice", "kale"], "currency": "shillings",
           "price": (50, 9000)},
    "kk": {"towns": ["Almaty", "Shymkent", "Taraz", "Karaganda", "Aktobe", "Pavlodar", "Kostanay", "Semey", "Turkistan", "Kyzylorda"],
           "crops": ["wheat", "barley", "potato", "sunflower", "maize", "tomato", "rice", "melon"], "currency": "tenge",
           "price": (200, 40000)},
    "bn": {"towns": ["Rajshahi", "Bogura", "Rangpur", "Sylhet", "Khulna", "Barishal", "Mymensingh", "Cumilla", "Jessore", "Dinajpur"],
           "crops": ["rice", "jute", "potato", "wheat", "mustard", "tomato", "lentil", "onion"], "currency": "taka",
           "price": (20, 5000)},
}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def F(name, kind, values=None, lo=None, hi=None, alts=(), desc="", optional=True):
    return {"name": name, "kind": kind, "values": values, "lo": lo, "hi": hi, "alts": list(alts), "desc": desc,
            "optional": optional}


def schemas(region):
    towns, crops = region["towns"], region["crops"]
    return {
        "farm_report": [
            F("crop", "enum", crops, alts=["crop_type"], optional=False),
            F("problem", "enum", ["pest", "disease", "drought", "flooding", "poor_soil", "storage_loss"], alts=["issue"], optional=False),
            F("symptoms", "enum_list", ["yellow_leaves", "spots_on_leaves", "wilting", "holes_in_leaves", "rotting",
                                        "stunted_growth", "insects_visible"], alts=["signs"],
              desc="all that are mentioned; empty list if none"),
            F("days_since_start", "int", lo=1, hi=30, alts=["duration_days"]),
            F("spreading", "bool", alts=["is_spreading"]),
            F("farm_size_hectares", "int", lo=1, hi=12, alts=["hectares"]),
            F("location", "enum", towns, alts=["town"]),
            F("urgency", "enum", ["low", "high"], alts=["priority"], desc="high only if the sender says it is urgent"),
        ],
        "clinic_intake": [
            F("age_years", "int", lo=1, hi=80, alts=["patient_age"], optional=False),
            F("sex", "enum", ["female", "male"], alts=["patient_sex"], optional=False),
            F("symptoms", "enum_list", ["fever", "cough", "headache", "diarrhea", "vomiting", "rash", "chest_pain",
                                        "difficulty_breathing", "body_pain"], alts=["complaints"], optional=False),
            F("days_sick", "int", lo=1, hi=14, alts=["illness_days"]),
            F("pregnant", "bool", alts=["is_pregnant"]),
            F("location", "enum", towns, alts=["village_or_town"]),
            F("danger_sign", "bool", alts=["refer_now"], optional=False,
              desc="true if symptoms include chest_pain or difficulty_breathing, otherwise false"),
        ],
        "civic_report": [
            F("issue", "enum", ["water_supply", "electricity", "road_damage", "waste_collection", "street_lighting",
                                "flooding", "school_building"], alts=["category"], optional=False),
            F("location", "enum", towns, alts=["area"]),
            F("duration_days", "int", lo=1, hi=60, alts=["days_ongoing"]),
            F("households_affected", "int", lo=2, hi=200, alts=["homes_affected"]),
            F("request", "enum", ["repair", "inspection", "information"], alts=["requested_action"]),
            F("urgency", "enum", ["low", "high"], alts=["priority"], desc="high only if the sender says it is urgent"),
        ],
        "market_message": [
            F("intent", "enum", ["sell", "buy", "price_check"], alts=["purpose"], optional=False),
            F("commodity", "enum", crops + ["goats", "eggs", "chickens"], alts=["product"], optional=False),
            F("quantity", "int", lo=1, hi=100, alts=["amount"]),
            F("unit", "enum", ["kg", "bag", "crate", "basket", "head"], alts=["unit_of_measure"]),
            F("price_per_unit", "int", lo=region["price"][0], hi=region["price"][1], alts=["unit_price"],
              desc=f"in {region['currency']}"),
            F("market", "enum", towns, alts=["market_town"]),
        ],
        "transport_request": [  # held out: test only
            F("origin", "enum", towns, alts=["from_town"], optional=False),
            F("destination", "enum", towns, alts=["to_town"], optional=False),
            F("passengers", "int", lo=1, hi=8, alts=["num_people"]),
            F("day", "enum", DAYS, alts=["travel_day"]),
            F("time_of_day", "enum", ["morning", "afternoon", "evening"], alts=["departure_time"]),
            F("has_luggage", "bool", alts=["luggage"]),
            F("vehicle", "enum", ["bus", "minibus", "motorbike", "car"], alts=["vehicle_type"]),
        ],
    }


SENDER = {"farm_report": "a smallholder farmer writing to a farm advice service",
          "clinic_intake": "a person writing to a community health line about themselves or a family member",
          "civic_report": "a resident writing to the local council's complaints line",
          "market_message": "a trader or farmer writing to a market information service",
          "transport_request": "a person writing to a transport booking line"}


def sample_record(schema_name, fields, rng):
    rec = {}
    for f in fields:
        k = f["kind"]
        if k == "enum":
            rec[f["name"]] = rng.choice(f["values"])
        elif k == "enum_list":
            rec[f["name"]] = sorted(rng.sample(f["values"], rng.randint(1, 3)), key=f["values"].index)
        elif k == "int":
            if f["name"] == "price_per_unit":
                v = rng.randint(f["lo"], f["hi"])
                rec[f["name"]] = int(round(v, -2)) if v >= 1000 else int(round(v, -1)) or 10
            else:
                rec[f["name"]] = rng.randint(f["lo"], f["hi"])
        elif k == "bool":
            rec[f["name"]] = rng.random() < 0.5
    # consistency rules
    if schema_name == "farm_report" and rec["problem"] not in ("pest", "disease"):
        rec["symptoms"] = []
    if schema_name == "clinic_intake":
        if rec["sex"] == "male" or not 16 <= rec["age_years"] <= 45:
            rec["pregnant"] = None
        rec["danger_sign"] = bool({"chest_pain", "difficulty_breathing"} & set(rec["symptoms"]))
    if schema_name == "market_message":
        if rec["commodity"] in ("goats", "chickens"):
            rec["unit"] = "head"
        if rec["intent"] == "price_check":
            rec["quantity"] = None
            rec["price_per_unit"] = None
    if schema_name == "transport_request":
        while rec["destination"] == rec["origin"]:
            rec["destination"] = rng.choice(fields[1]["values"])
    # leave 0 to 2 optional facts out of the message: their label is null
    opt = [f["name"] for f in fields if f["optional"] and rec.get(f["name"]) is not None]
    for name in rng.sample(opt, min(len(opt), rng.choice([0, 0, 1, 1, 2]))):
        rec[name] = None
    if schema_name == "clinic_intake" and rec["symptoms"] == []:
        rec["symptoms"] = ["fever"]
    return rec


def human(v):
    return v.replace("_", " ") if isinstance(v, str) else v


def facts(schema_name, rec, region):
    """English fact list handed to the message writer (only non-null fields)."""
    out = []
    for k, v in rec.items():
        if v is None or k == "danger_sign":
            continue
        if isinstance(v, list):
            if v:
                out.append(f"{k.replace('_', ' ')}: {', '.join(human(x) for x in v)}")
        elif isinstance(v, bool):
            out.append(f"{k.replace('_', ' ')}: {'yes' if v else 'no'}")
        elif k == "price_per_unit":
            out.append(f"price: {v} {region['currency']} per {human(rec.get('unit') or 'unit')}")
        elif k == "urgency":
            out.append("the sender says it is urgent" if v == "high" else "the sender says there is no rush")
        else:
            out.append(f"{k.replace('_', ' ')}: {human(v)}")
    return out


INSTRUCTIONS = [
    "Extract the information in the message below into JSON that follows this schema. Use only the allowed values. "
    "Use null for anything the message does not say. Output only the JSON.",
    "Read the message and fill in the JSON schema below. Values must come from the allowed lists; write null when "
    "the message does not give a value. Return only the JSON object.",
    "Convert this message into a structured record. Follow the schema exactly, use only allowed values, and use null "
    "for missing information. Reply with JSON only.",
    "You are an intake assistant. Turn the message into JSON matching the schema. Allowed values only; null if not "
    "stated. No other text.",
]


def render_schema(fields, names, rng):
    style = rng.choice(["json", "list"])
    lines = []
    for f in fields:
        n = names[f["name"]]
        if f["kind"] == "enum":
            t = "one of " + json.dumps(f["values"])
        elif f["kind"] == "enum_list":
            t = "list of zero or more of " + json.dumps(f["values"])
        elif f["kind"] == "int":
            t = "integer"
        else:
            t = "true or false"
        nullable = "" if not f["optional"] else (" or null" if style == "json" else ", or null")
        d = f" ({f['desc']})" if f["desc"] else ""
        lines.append(f'  "{n}": {t}{nullable}{d}' if style == "json" else f"- {n}: {t}{nullable}{d}")
    return "{\n" + ",\n".join(lines) + "\n}" if style == "json" else "\n".join(lines)


def make_prompt(fields, message, rng):
    names = {f["name"]: (rng.choice(f["alts"]) if f["alts"] and rng.random() < 0.3 else f["name"]) for f in fields}
    order = fields[:]
    if rng.random() < 0.3:
        rng.shuffle(order)
    prompt = f"{rng.choice(INSTRUCTIONS)}\n\nSchema:\n{render_schema(order, names, rng)}\n\nMessage:\n{message}"
    return prompt, names, order


def label(rec, names, order):
    return json.dumps({names[f["name"]]: rec.get(f["name"]) for f in order}, ensure_ascii=False)
