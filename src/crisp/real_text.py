"""
Deterministic generator for realistic text-based memory facts.

Produces JSONL files:
  data/real_text_facts.jsonl
  data/real_text_queries.jsonl

All facts are template-generated; no private data; no API calls.
Embedder used downstream: sklearn HashingVectorizer char 3-5 grams + random
projection (WEAK/LOCAL - lexical only; NOT semantic).
"""
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Entity templates (fully generated, no real data)
# ---------------------------------------------------------------------------

_PEOPLE = [
    ("Jonathan Miller",  "Jon Miller",    "software engineer"),
    ("Elizabeth Chen",   "Liz Chen",      "data scientist"),
    ("Robert Nguyen",    "Bob Nguyen",     "product manager"),
    ("Catherine Lopez",  "Cat Lopez",     "research analyst"),
    ("Michael Brown",    "Mike Brown",    "operations lead"),
    ("Samantha Willis",  "Sam Willis",    "project coordinator"),
    ("Alexander Stone",  "Alex Stone",    "tech lead"),
    ("Patricia Kim",     "Pat Kim",       "ux designer"),
    ("Benjamin Patel",   "Ben Patel",     "devops engineer"),
    ("Veronica Hall",    "Vero Hall",     "data engineer"),
]

_CITIES = [
    ("New York City",  "NYC",   "United States",  "English",  "New York City Metro Area"),
    ("Los Angeles",    "LA",    "United States",  "English",  "Greater Los Angeles"),
    ("San Francisco",  "SF",    "United States",  "English",  "Bay Area"),
    ("Chicago",        None,    "United States",  "English",  "Chicago Metro"),
    ("Boston",         None,    "United States",  "English",  "Greater Boston"),
    ("Seattle",        None,    "United States",  "English",  "Puget Sound Region"),
    ("Austin",         None,    "United States",  "English",  "Austin Metro"),
    ("Denver",         None,    "United States",  "English",  "Front Range"),
    ("Atlanta",        None,    "United States",  "English",  "Metro Atlanta"),
    ("Miami",          None,    "United States",  "English",  "South Florida"),
]

_UNIVERSITIES = [
    ("New York University",       "NYU",   "New York",     "private"),
    ("University of California",  "UC",    "California",   "public"),
    ("Massachusetts Institute of Technology", "MIT", "Cambridge", "private"),
    ("Stanford University",       "Stanford", "Palo Alto", "private"),
    ("Carnegie Mellon University","CMU",   "Pittsburgh",   "private"),
    ("Georgia Institute of Technology", "Georgia Tech", "Atlanta", "public"),
    ("University of Michigan",    "UMich", "Ann Arbor",    "public"),
    ("University of Texas",       "UT",    "Austin",       "public"),
    ("University of Washington",  "UW",    "Seattle",      "public"),
    ("Northeastern University",   "NEU",   "Boston",       "private"),
]

_COMPANIES = [
    ("Quantum Dynamics Inc",  "QDI",   "cloud computing",    "San Francisco"),
    ("Apex Solutions",        "Apex",  "data analytics",     "New York"),
    ("Vertex Labs",           "VL",    "machine learning",   "Seattle"),
    ("Meridian Technologies", "MT",    "enterprise software","Austin"),
    ("Nexus Platforms",       "NP",    "dev tools",          "Boston"),
    ("Summit Robotics",       "SR",    "robotics",           "Pittsburgh"),
    ("Cascade Systems",       "CS",    "networking",         "Denver"),
    ("Horizon Computing",     "HC",    "high performance",   "Atlanta"),
    ("Stellar Analytics",     "SA",    "business intel",     "Chicago"),
    ("Pinnacle Digital",      "PD",    "digital marketing",  "Miami"),
]

_PROJECTS = [
    ("Project Atlas",   "atlas_proj",  "Q1 2025",  "Elizabeth Chen"),
    ("Project Beacon",  "beacon_proj", "Q2 2025",  "Jonathan Miller"),
    ("Project Cascade", "casc_proj",   "Q3 2025",  "Alexander Stone"),
    ("Project Delta",   "delta_proj",  "Q4 2025",  "Samantha Willis"),
    ("Project Echo",    "echo_proj",   "Q1 2026",  "Michael Brown"),
]

_COURSES = [
    ("CS 101",  "Introduction to Programming",  "Python",     "Monday"),
    ("CS 201",  "Data Structures",              "Java",       "Tuesday"),
    ("CS 301",  "Machine Learning",             "Python",     "Wednesday"),
    ("CS 401",  "Distributed Systems",          "Go",         "Thursday"),
    ("CS 501",  "Deep Learning",                "PyTorch",    "Friday"),
]

_MEETINGS = [
    ("Team Standup",    "daily",     "9:00 AM",   "Zoom"),
    ("Sprint Review",   "biweekly",  "2:00 PM",   "Teams"),
    ("Design Review",   "weekly",    "11:00 AM",  "Conference Room A"),
    ("All-Hands",       "monthly",   "3:00 PM",   "Main Auditorium"),
    ("1-on-1",          "weekly",    "10:00 AM",  "Manager Office"),
]

_PREFERENCES = [
    ("editor",    "vim",       "Visual Studio Code"),
    ("language",  "Python",    "TypeScript"),
    ("os",        "macOS",     "Linux"),
    ("theme",     "dark",      "light"),
    ("framework", "Flask",     "FastAPI"),
]

# ---------------------------------------------------------------------------
# Paraphrase templates per attribute type
# ---------------------------------------------------------------------------

_ATTR_PARAPHRASES = {
    "role": [
        "What does {entity} do?",
        "Job title of {entity}?",
        "What is the role of {entity}?",
        "{entity}'s position?",
        "What is {entity}'s job?",
    ],
    "alias": [
        "What is another name for {entity}?",
        "Short form of {entity}?",
        "How is {entity} also known?",
        "Abbreviation for {entity}?",
    ],
    "location": [
        "Where is {entity} based?",
        "Location of {entity}?",
        "What city is {entity} in?",
        "{entity} headquarters?",
    ],
    "industry": [
        "What sector is {entity} in?",
        "Industry of {entity}?",
        "{entity}'s field?",
        "What does {entity} specialize in?",
    ],
    "lead": [
        "Who leads {entity}?",
        "{entity} project manager?",
        "Who is responsible for {entity}?",
        "Lead of {entity}?",
    ],
    "deadline": [
        "When is {entity} due?",
        "Deadline for {entity}?",
        "{entity} timeline?",
        "Schedule for {entity}?",
    ],
    "language": [
        "What programming language for {entity}?",
        "Tech stack for {entity}?",
        "{entity} uses which language?",
        "Language in {entity}?",
    ],
    "time": [
        "When is {entity}?",
        "Time of {entity}?",
        "{entity} schedule?",
        "What time does {entity} start?",
    ],
    "platform": [
        "Where does {entity} happen?",
        "Platform for {entity}?",
        "{entity} held on which system?",
        "Meeting platform for {entity}?",
    ],
    "value": [
        "What is the current {entity} setting?",
        "Current {entity} preference?",
        "{entity} is set to what?",
        "What is {entity} configured as?",
    ],
}


def _make_typo(name: str, rng: random.Random) -> str:
    """Create a simple typo by substituting one character."""
    if len(name) < 3:
        return name + "x"
    idx = rng.randint(1, len(name) - 2)
    chars = list(name)
    orig = chars[idx].lower()
    candidates = [c for c in "abcdefghijklmnopqrstuvwxyz" if c != orig]
    chars[idx] = rng.choice(candidates)
    return "".join(chars)


def generate_facts_and_queries(seed: int = 42) -> Tuple[List[dict], List[dict]]:
    """
    Generate a deterministic set of facts and queries.

    Returns (facts, queries) where each element is a dict ready for JSONL.

    Fact schema:
      keyid, entity, attribute, value, value_old (if update), fact_type,
      entity_type, t (write order)

    Query schema:
      qid, keyid, query_text, query_type, gold_value, stale_value (optional),
      notes
    """
    rng = random.Random(seed)
    facts: List[dict] = []
    queries: List[dict] = []
    t = 0  # write-order counter

    # -----------------------------------------------------------------------
    # 1. PEOPLE — role attribute (with alias + typo + updates)
    # -----------------------------------------------------------------------
    for i, (canon, alias, role_v1) in enumerate(_PEOPLE):
        kid = f"person_{i}"
        # Initial fact
        facts.append({
            "keyid": kid,
            "entity": canon,
            "attribute": "role",
            "value": role_v1,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "person",
            "t": t,
        })
        t += 1

        # Exact query
        queries.append({
            "qid": f"q_person_{i}_exact",
            "keyid": kid,
            "query_text": canon,
            "query_type": "exact",
            "gold_value": role_v1,
            "stale_value": None,
            "notes": "exact entity name",
        })

        # Paraphrase query
        para_tmpl = rng.choice(_ATTR_PARAPHRASES["role"])
        queries.append({
            "qid": f"q_person_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=canon),
            "query_type": "paraphrase",
            "gold_value": role_v1,
            "stale_value": None,
            "notes": "paraphrased question template",
        })

        # Alias query (explicit — alias does NOT share chars with canon for abbrev forms)
        if alias is not None:
            facts.append({
                "keyid": f"alias_{kid}",
                "entity": alias,
                "attribute": "alias_of",
                "value": kid,  # points to canonical keyid
                "value_old": None,
                "fact_type": "alias",
                "entity_type": "person",
                "t": t,
            })
            t += 1
            queries.append({
                "qid": f"q_person_{i}_alias",
                "keyid": kid,  # gold answer is CANONICAL keyid's value
                "query_text": alias,
                "query_type": "alias",
                "gold_value": role_v1,
                "stale_value": None,
                "notes": f"alias '{alias}' -> canonical '{canon}'",
            })

        # Typo query
        typo = _make_typo(canon, rng)
        queries.append({
            "qid": f"q_person_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": role_v1,
            "stale_value": None,
            "notes": f"typo of '{canon}'",
        })

    # -----------------------------------------------------------------------
    # 2. PEOPLE UPDATES — role changes over time
    # -----------------------------------------------------------------------
    update_map = {
        0: "senior software engineer",
        2: "director of engineering",
        5: "senior project coordinator",
        7: "head of ux research",
    }
    for person_i, new_role in update_map.items():
        canon, alias, old_role = _PEOPLE[person_i]
        kid = f"person_{person_i}"
        facts.append({
            "keyid": kid,
            "entity": canon,
            "attribute": "role",
            "value": new_role,
            "value_old": old_role,
            "fact_type": "update",
            "entity_type": "person",
            "t": t,
        })
        t += 1

        # Update query: should return new value
        queries.append({
            "qid": f"q_person_{person_i}_update",
            "keyid": kid,
            "query_text": canon,
            "query_type": "update",
            "gold_value": new_role,
            "stale_value": old_role,
            "notes": f"role updated: '{old_role}' -> '{new_role}'",
        })

        # Stale query: old value should NOT be returned
        queries.append({
            "qid": f"q_person_{person_i}_stale",
            "keyid": kid,
            "query_text": canon,
            "query_type": "stale",
            "gold_value": new_role,
            "stale_value": old_role,
            "notes": f"stale role was '{old_role}'; correct is '{new_role}'",
        })

    # -----------------------------------------------------------------------
    # 3. CITIES — location/region attribute
    # -----------------------------------------------------------------------
    for i, city_row in enumerate(_CITIES):
        name, abbrev, country, lang, region = city_row
        kid = f"city_{i}"
        facts.append({
            "keyid": kid,
            "entity": name,
            "attribute": "region",
            "value": region,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "city",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_city_{i}_exact",
            "keyid": kid,
            "query_text": name,
            "query_type": "exact",
            "gold_value": region,
            "stale_value": None,
            "notes": "exact city name",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["location"])
        queries.append({
            "qid": f"q_city_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=name),
            "query_type": "paraphrase",
            "gold_value": region,
            "stale_value": None,
            "notes": "paraphrased location query",
        })

        if abbrev is not None:
            facts.append({
                "keyid": f"alias_city_{i}",
                "entity": abbrev,
                "attribute": "alias_of",
                "value": kid,
                "value_old": None,
                "fact_type": "alias",
                "entity_type": "city",
                "t": t,
            })
            t += 1
            queries.append({
                "qid": f"q_city_{i}_alias",
                "keyid": kid,
                "query_text": abbrev,
                "query_type": "alias",
                "gold_value": region,
                "stale_value": None,
                "notes": f"alias '{abbrev}' -> '{name}'",
            })

        typo = _make_typo(name, rng)
        queries.append({
            "qid": f"q_city_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": region,
            "stale_value": None,
            "notes": f"typo of '{name}'",
        })

    # -----------------------------------------------------------------------
    # 4. UNIVERSITIES — with aliases (NYU etc.) + confusables
    # -----------------------------------------------------------------------
    for i, (full_name, abbrev, location, univ_type) in enumerate(_UNIVERSITIES):
        kid = f"univ_{i}"
        facts.append({
            "keyid": kid,
            "entity": full_name,
            "attribute": "location",
            "value": location,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "university",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_univ_{i}_exact",
            "keyid": kid,
            "query_text": full_name,
            "query_type": "exact",
            "gold_value": location,
            "stale_value": None,
            "notes": "exact university name",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["location"])
        queries.append({
            "qid": f"q_univ_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=full_name),
            "query_type": "paraphrase",
            "gold_value": location,
            "stale_value": None,
            "notes": "paraphrased",
        })

        if abbrev is not None:
            facts.append({
                "keyid": f"alias_univ_{i}",
                "entity": abbrev,
                "attribute": "alias_of",
                "value": kid,
                "value_old": None,
                "fact_type": "alias",
                "entity_type": "university",
                "t": t,
            })
            t += 1
            queries.append({
                "qid": f"q_univ_{i}_alias",
                "keyid": kid,
                "query_text": abbrev,
                "query_type": "alias",
                "gold_value": location,
                "stale_value": None,
                "notes": f"alias '{abbrev}' -> '{full_name}'; chars differ -> embedding miss expected",
            })

        typo = _make_typo(full_name, rng)
        queries.append({
            "qid": f"q_univ_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": location,
            "stale_value": None,
            "notes": f"typo of '{full_name}'",
        })

    # -----------------------------------------------------------------------
    # 5. COMPANIES — industry + location + updates
    # -----------------------------------------------------------------------
    for i, (full_name, abbrev, industry, loc) in enumerate(_COMPANIES):
        kid = f"company_{i}"
        facts.append({
            "keyid": kid,
            "entity": full_name,
            "attribute": "industry",
            "value": industry,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "company",
            "t": t,
        })
        t += 1

        facts.append({
            "keyid": f"{kid}_loc",
            "entity": full_name,
            "attribute": "location",
            "value": loc,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "company",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_company_{i}_exact",
            "keyid": kid,
            "query_text": full_name,
            "query_type": "exact",
            "gold_value": industry,
            "stale_value": None,
            "notes": "exact company name",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["industry"])
        queries.append({
            "qid": f"q_company_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=full_name),
            "query_type": "paraphrase",
            "gold_value": industry,
            "stale_value": None,
            "notes": "paraphrased industry query",
        })

        # Alias
        if abbrev is not None:
            facts.append({
                "keyid": f"alias_company_{i}",
                "entity": abbrev,
                "attribute": "alias_of",
                "value": kid,
                "value_old": None,
                "fact_type": "alias",
                "entity_type": "company",
                "t": t,
            })
            t += 1
            queries.append({
                "qid": f"q_company_{i}_alias",
                "keyid": kid,
                "query_text": abbrev,
                "query_type": "alias",
                "gold_value": industry,
                "stale_value": None,
                "notes": f"alias '{abbrev}' -> '{full_name}'",
            })

        typo = _make_typo(full_name, rng)
        queries.append({
            "qid": f"q_company_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": industry,
            "stale_value": None,
            "notes": f"typo of '{full_name}'",
        })

    # Company industry updates (simulate pivot)
    company_updates = {
        0: "quantum computing",   # QDI pivots
        3: "cloud infrastructure",  # Meridian pivots
        7: "AI infrastructure",   # Horizon pivots
    }
    for ci, new_industry in company_updates.items():
        full_name, abbrev, old_industry, loc = _COMPANIES[ci]
        kid = f"company_{ci}"
        facts.append({
            "keyid": kid,
            "entity": full_name,
            "attribute": "industry",
            "value": new_industry,
            "value_old": old_industry,
            "fact_type": "update",
            "entity_type": "company",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_company_{ci}_update",
            "keyid": kid,
            "query_text": full_name,
            "query_type": "update",
            "gold_value": new_industry,
            "stale_value": old_industry,
            "notes": f"industry changed: '{old_industry}' -> '{new_industry}'",
        })

        queries.append({
            "qid": f"q_company_{ci}_stale",
            "keyid": kid,
            "query_text": full_name,
            "query_type": "stale",
            "gold_value": new_industry,
            "stale_value": old_industry,
            "notes": f"stale industry was '{old_industry}'",
        })

    # -----------------------------------------------------------------------
    # 6. PROJECTS — lead + deadline attributes
    # -----------------------------------------------------------------------
    for i, (proj_name, proj_id, deadline, lead) in enumerate(_PROJECTS):
        kid = f"project_{i}"
        facts.append({
            "keyid": kid,
            "entity": proj_name,
            "attribute": "lead",
            "value": lead,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "project",
            "t": t,
        })
        t += 1

        facts.append({
            "keyid": f"{kid}_dl",
            "entity": proj_name,
            "attribute": "deadline",
            "value": deadline,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "project",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_project_{i}_exact",
            "keyid": kid,
            "query_text": proj_name,
            "query_type": "exact",
            "gold_value": lead,
            "stale_value": None,
            "notes": "exact project name",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["lead"])
        queries.append({
            "qid": f"q_project_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=proj_name),
            "query_type": "paraphrase",
            "gold_value": lead,
            "stale_value": None,
            "notes": "paraphrased lead query",
        })

        typo = _make_typo(proj_name, rng)
        queries.append({
            "qid": f"q_project_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": lead,
            "stale_value": None,
            "notes": f"typo of '{proj_name}'",
        })

    # Project lead updates
    project_updates = {
        0: "Alexander Stone",  # Atlas lead changes
        2: "Patricia Kim",     # Cascade lead changes
    }
    for pi, new_lead in project_updates.items():
        proj_name, proj_id, deadline, old_lead = _PROJECTS[pi]
        kid = f"project_{pi}"
        facts.append({
            "keyid": kid,
            "entity": proj_name,
            "attribute": "lead",
            "value": new_lead,
            "value_old": old_lead,
            "fact_type": "update",
            "entity_type": "project",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_project_{pi}_update",
            "keyid": kid,
            "query_text": proj_name,
            "query_type": "update",
            "gold_value": new_lead,
            "stale_value": old_lead,
            "notes": f"lead changed: '{old_lead}' -> '{new_lead}'",
        })

        queries.append({
            "qid": f"q_project_{pi}_stale",
            "keyid": kid,
            "query_text": proj_name,
            "query_type": "stale",
            "gold_value": new_lead,
            "stale_value": old_lead,
            "notes": f"stale lead was '{old_lead}'",
        })

    # -----------------------------------------------------------------------
    # 7. COURSES — language and time attributes
    # -----------------------------------------------------------------------
    for i, (code, title, lang, day) in enumerate(_COURSES):
        kid = f"course_{i}"
        facts.append({
            "keyid": kid,
            "entity": code,
            "attribute": "language",
            "value": lang,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "course",
            "t": t,
        })
        t += 1

        facts.append({
            "keyid": f"{kid}_day",
            "entity": code,
            "attribute": "day",
            "value": day,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "course",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_course_{i}_exact",
            "keyid": kid,
            "query_text": code,
            "query_type": "exact",
            "gold_value": lang,
            "stale_value": None,
            "notes": "exact course code",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["language"])
        queries.append({
            "qid": f"q_course_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=code),
            "query_type": "paraphrase",
            "gold_value": lang,
            "stale_value": None,
            "notes": "paraphrased language query",
        })

        typo = _make_typo(code, rng)
        queries.append({
            "qid": f"q_course_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": lang,
            "stale_value": None,
            "notes": f"typo of course code '{code}'",
        })

    # Course language update (course switched language)
    facts.append({
        "keyid": "course_2",
        "entity": "CS 301",
        "attribute": "language",
        "value": "PyTorch",
        "value_old": "Python",
        "fact_type": "update",
        "entity_type": "course",
        "t": t,
    })
    t += 1
    queries.append({
        "qid": "q_course_2_update",
        "keyid": "course_2",
        "query_text": "CS 301",
        "query_type": "update",
        "gold_value": "PyTorch",
        "stale_value": "Python",
        "notes": "CS 301 language updated Python -> PyTorch",
    })
    queries.append({
        "qid": "q_course_2_stale",
        "keyid": "course_2",
        "query_text": "CS 301",
        "query_type": "stale",
        "gold_value": "PyTorch",
        "stale_value": "Python",
        "notes": "stale language was Python",
    })

    # -----------------------------------------------------------------------
    # 8. MEETINGS — platform and time attributes
    # -----------------------------------------------------------------------
    for i, (meeting_name, freq, mtime, platform) in enumerate(_MEETINGS):
        kid = f"meeting_{i}"
        facts.append({
            "keyid": kid,
            "entity": meeting_name,
            "attribute": "platform",
            "value": platform,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "meeting",
            "t": t,
        })
        t += 1

        facts.append({
            "keyid": f"{kid}_time",
            "entity": meeting_name,
            "attribute": "time",
            "value": mtime,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "meeting",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_meeting_{i}_exact",
            "keyid": kid,
            "query_text": meeting_name,
            "query_type": "exact",
            "gold_value": platform,
            "stale_value": None,
            "notes": "exact meeting name",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["platform"])
        queries.append({
            "qid": f"q_meeting_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=meeting_name),
            "query_type": "paraphrase",
            "gold_value": platform,
            "stale_value": None,
            "notes": "paraphrased platform query",
        })

        typo = _make_typo(meeting_name, rng)
        queries.append({
            "qid": f"q_meeting_{i}_typo",
            "keyid": kid,
            "query_text": typo,
            "query_type": "typo",
            "gold_value": platform,
            "stale_value": None,
            "notes": f"typo of '{meeting_name}'",
        })

    # Meeting platform update
    facts.append({
        "keyid": "meeting_1",
        "entity": "Sprint Review",
        "attribute": "platform",
        "value": "Zoom",
        "value_old": "Teams",
        "fact_type": "update",
        "entity_type": "meeting",
        "t": t,
    })
    t += 1
    queries.append({
        "qid": "q_meeting_1_update",
        "keyid": "meeting_1",
        "query_text": "Sprint Review",
        "query_type": "update",
        "gold_value": "Zoom",
        "stale_value": "Teams",
        "notes": "Sprint Review moved from Teams to Zoom",
    })
    queries.append({
        "qid": "q_meeting_1_stale",
        "keyid": "meeting_1",
        "query_text": "Sprint Review",
        "query_type": "stale",
        "gold_value": "Zoom",
        "stale_value": "Teams",
        "notes": "stale platform was Teams",
    })

    # -----------------------------------------------------------------------
    # 9. PREFERENCES — current value + updates
    # -----------------------------------------------------------------------
    for i, (pref_name, old_val, new_val) in enumerate(_PREFERENCES):
        kid = f"pref_{i}"
        # Initial preference
        facts.append({
            "keyid": kid,
            "entity": pref_name,
            "attribute": "value",
            "value": old_val,
            "value_old": None,
            "fact_type": "initial",
            "entity_type": "preference",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_pref_{i}_exact",
            "keyid": kid,
            "query_text": pref_name,
            "query_type": "exact",
            "gold_value": old_val,
            "stale_value": None,
            "notes": "exact pref name before update",
        })

        # Update preference
        facts.append({
            "keyid": kid,
            "entity": pref_name,
            "attribute": "value",
            "value": new_val,
            "value_old": old_val,
            "fact_type": "update",
            "entity_type": "preference",
            "t": t,
        })
        t += 1

        queries.append({
            "qid": f"q_pref_{i}_update",
            "keyid": kid,
            "query_text": pref_name,
            "query_type": "update",
            "gold_value": new_val,
            "stale_value": old_val,
            "notes": f"pref '{pref_name}' changed: '{old_val}' -> '{new_val}'",
        })

        queries.append({
            "qid": f"q_pref_{i}_stale",
            "keyid": kid,
            "query_text": pref_name,
            "query_type": "stale",
            "gold_value": new_val,
            "stale_value": old_val,
            "notes": f"stale pref was '{old_val}'",
        })

        para_tmpl = rng.choice(_ATTR_PARAPHRASES["value"])
        queries.append({
            "qid": f"q_pref_{i}_para",
            "keyid": kid,
            "query_text": para_tmpl.format(entity=pref_name),
            "query_type": "paraphrase",
            "gold_value": new_val,
            "stale_value": old_val,
            "notes": "paraphrased preference query after update",
        })

    # -----------------------------------------------------------------------
    # 10. DISTRACTOR FACTS (similar entity names — confusables)
    # -----------------------------------------------------------------------
    # Similar names to people/companies but different values — test collision
    _CONFUSABLES = [
        # (confusable_entity_name, similar_to_keyid, attribute, value)
        ("Jonathan Mills",    "person_0", "role", "marketing manager"),
        ("Jon Millard",       "person_0", "role", "financial analyst"),
        ("Elizabeth Cheng",   "person_1", "role", "research scientist"),
        ("Michael Burns",     "person_4", "role", "legal counsel"),
        ("Quantum Dynamics",  "company_0", "industry", "defense contracting"),
        ("Apex Solution",     "company_1", "industry", "consulting"),
        ("Stanford Univ",     "univ_3", "location", "Stanford"),
        ("New York Univ",     "univ_0", "location", "New York"),
    ]

    for i, (confuse_name, similar_to, attr, confuse_val) in enumerate(_CONFUSABLES):
        kid = f"confusable_{i}"
        facts.append({
            "keyid": kid,
            "entity": confuse_name,
            "attribute": attr,
            "value": confuse_val,
            "value_old": None,
            "fact_type": "distractor",
            "entity_type": "confusable",
            "t": t,
        })
        t += 1
        # NOTE: no queries for confusables — they're distractors in the bank

    # -----------------------------------------------------------------------
    # 11. SIMILAR-ENTITY QUERIES (queries that could collide with confusables)
    # -----------------------------------------------------------------------
    # Query the CANONICAL entities that have confusable distractors stored
    # These test whether the method retrieves the correct value vs distractor
    collision_tests = [
        ("person_0",   "Jonathan Miller",  "software engineer",       "Jon Miller"),
        ("person_1",   "Elizabeth Chen",   "data scientist",          "Liz Chen"),
        ("person_4",   "Michael Brown",    "operations lead",         "Mike Brown"),
        ("company_0",  "Quantum Dynamics Inc", "cloud computing",     "QDI"),
        ("company_1",  "Apex Solutions",   "data analytics",          "Apex"),
        ("univ_3",     "Stanford University", "Palo Alto",            "Stanford"),
        ("univ_0",     "New York University", "New York",             "NYU"),
    ]
    for qkid, entity_name, gold_val, alias_hint in collision_tests:
        queries.append({
            "qid": f"q_collision_{qkid}",
            "keyid": qkid,
            "query_text": entity_name,
            "query_type": "similar_entity",
            "gold_value": gold_val,
            "stale_value": None,
            "notes": f"confusable distractor entities present; alias hint: '{alias_hint}'",
        })

    # -----------------------------------------------------------------------
    # 12. BUDGET-PRESSURE QUERIES (same as exact but marked for budget test)
    # -----------------------------------------------------------------------
    budget_keys = [
        ("person_0", "Jonathan Miller", "senior software engineer"),
        ("company_0", "Quantum Dynamics Inc", "quantum computing"),
        ("city_0", "New York City", "New York City Metro Area"),
        ("univ_0", "New York University", "New York"),
        ("project_0", "Project Atlas", "Alexander Stone"),
        ("meeting_0", "Team Standup", "Zoom"),
        ("pref_0", "editor", "Visual Studio Code"),
    ]
    for kid, entity_name, gold_val in budget_keys:
        queries.append({
            "qid": f"q_budget_{kid}",
            "keyid": kid,
            "query_text": entity_name,
            "query_type": "budget_pressure",
            "gold_value": gold_val,
            "stale_value": None,
            "notes": "same as exact but measured under low-budget conditions",
        })

    return facts, queries


def write_jsonl(data: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in data:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    repo = Path(__file__).resolve().parents[2]
    facts, queries = generate_facts_and_queries(seed=42)
    write_jsonl(facts, repo / "data" / "real_text_facts.jsonl")
    write_jsonl(queries, repo / "data" / "real_text_queries.jsonl")
    print(f"Wrote {len(facts)} facts -> data/real_text_facts.jsonl")
    print(f"Wrote {len(queries)} queries -> data/real_text_queries.jsonl")

    # Summary by query type
    from collections import Counter
    qtypes = Counter(q["query_type"] for q in queries)
    print("Query type counts:", dict(qtypes))
    ftypes = Counter(f["fact_type"] for f in facts)
    print("Fact type counts:", dict(ftypes))


if __name__ == "__main__":
    main()
