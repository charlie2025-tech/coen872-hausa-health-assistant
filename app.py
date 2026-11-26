"""
Hausa-English public-health assistant (COEN872 capstone).

Answers questions in Hausa or English, by text or voice, using only:
  - NCDC weekly epidemiological reports (case counts),
  - NCDC public advisories,
  - WHO fact sheets.
It shows its sources and says so when it does not have verified information.

Pipeline: Hausa question -> NLLB to English -> Qwen reads the question (code checks that reading)
          -> route: count table / missing week / retrieval / off-topic / clarify
          -> answer in English -> NLLB to Hausa (disease names and numbers protected) -> optional speech.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import io, json, re, csv, time, subprocess
import datetime as _dt
import numpy as np
import torch
import streamlit as st
import scipy.io.wavfile
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSeq2SeqLM, VitsModel, pipeline
from streamlit_mic_recorder import mic_recorder

CACHE = os.environ.get("MODEL_CACHE", "/content/drive/MyDrive/model_cache")
LOG_PATH = "interaction_log.jsonl"
LOG_INTERACTIONS = os.environ.get("LOG_INTERACTIONS", "0") == "1"   # off by default; set to 1 for your own testing


# =====================================================================================
# 1. GLOSSARY: disease names that must never be mistranslated
#    (English variants, Hausa term or None to keep the English name, English name)
#    Hausa terms for TB and HIV/AIDS still need a native speaker's check.
# =====================================================================================
GLOSSARY = [
    (["acute flaccid paralysis", "afp"],                  None,                   "Acute Flaccid Paralysis"),
    (["cerebrospinal meningitis", "meningitis", "csm"],   "sankarau",             "meningitis"),
    (["lassa fever", "lassa"],                            "zazzabin Lassa",       "Lassa fever"),
    (["monkeypox", "mpox"],                               "kyandar biri",         "mpox"),
    (["measles"],                                         "kyanda",               "measles"),
    (["cholera"],                                         "kwalara",              "cholera"),
    (["polio"],                                           "shan inna",            "polio"),
    (["malaria"],                                         "zazzabin cizon sauro", "malaria"),
    (["coronavirus disease", "covid-19", "covid", "coronavirus"], None,           "COVID-19"),
    (["yellow fever"],                                    None,                   "yellow fever"),
    (["diphtheria"],                                      None,                   "diphtheria"),
    (["typhoid"],                                         None,                   "typhoid"),
    (["influenza", "flu"],                                None,                   "influenza"),
    (["ebola"],                                           None,                   "Ebola"),
    (["hmpv"],                                            None,                   "HMPV"),
    (["hiv/aids", "hiv"],                                 None,                   "HIV"),
    (["tuberculosis"],                                    "tarin fuka",           "tuberculosis"),
    (["dengue"],                                          None,                   "dengue"),
    (["chikungunya"],                                     None,                   "chikungunya"),
]
HA_TERMS = sorted([("kyandar biri", "mpox"), ("kyanda", "measles"), ("kwalara", "cholera"),
                   ("sankarau", "meningitis"), ("shan inna", "polio"),
                   ("zazzabin cizon sauro", "malaria"), ("zazzabin lassa", "Lassa fever"),
                   ("tarin fuka", "tuberculosis"), ("ƙanjamau", "AIDS"), ("kanjamau", "AIDS")],
                  key=lambda x: -len(x[0]))
TERM_PAIRS_EN2HA = [(v, ha or en) for variants, ha, en in GLOSSARY for v in variants]
NUM_RE = r"\b\d+(?:,\d{3})*(?:\.\d+)?%?"
WORDS2NUM = {w: str(n) for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}

# Disease words for the simple rule-based router (used only if the AI reading fails)
DISEASE_TERMS = {
    "Lassa Fever": ["lassa", "zazzabin lassa"], "Cholera": ["cholera", "kwalara"],
    "Measles": ["measles", "kyanda"], "Mpox": ["mpox", "monkeypox", "monkey pox", "kyandar biri"],
    "Yellow Fever": ["yellow fever"], "Cerebrospinal Meningitis": ["meningitis", "csm", "sankarau"],
    "Acute Flaccid Paralysis": ["polio", "afp", "acute flaccid", "shan inna"],
    "Coronavirus Disease": ["covid", "coronavirus", "corona"], "Diphtheria": ["diphtheria"],
    "National Influenza Sentinel Surveillance": ["influenza", "flu"],
}
TERM_LIST = sorted(((t, d) for d, ts in DISEASE_TERMS.items() for t in ts), key=lambda x: -len(x[0]))
FIELD_TERMS = {"suspected": ["suspect", "zargi"], "confirmed": ["confirm", "tabbat"],
               "deaths": ["death", "died", "dead", "killed", "mutu"]}


# =====================================================================================
# 2. FIXED MESSAGES AND PROMPTS (the Hausa wording needs a native speaker's check)
# =====================================================================================
ABSTAIN = {
    "en": "I don't have enough verified information to answer that. Please ask a health worker or call the NCDC toll-free line on 6232.",
    "ha": "Ba ni da isasshen tabbataccen bayani don amsa wannan. Da fatan za a tambayi ma'aikacin lafiya ko a kira layin NCDC na kyauta a 6232.",
}
MISSING = {
    "en": "I don't have an NCDC report for week {w} of {y}. The latest available weekly report is week {lw} of {ly}.",
    "ha": "Babu rahoton NCDC na mako na {w} na shekarar {y}. Rahoton mako-mako na baya-bayan nan shi ne na mako na {lw} na shekarar {ly}.",
}
OFFTOPIC = {
    "en": "I can only answer questions about public health in Nigeria, using NCDC and WHO information. Please ask a health question.",
    "ha": "Zan iya amsa tambayoyi ne kawai game da lafiyar jama'a a Najeriya, daga bayanan NCDC da WHO. Da fatan za a yi tambayar lafiya.",
}
CLARIFY = {
    "en": "I'm not sure what you are asking. Could you say which disease you mean and what you want to know, for example symptoms, prevention or case numbers?",
    "ha": "Ban gane abin da kake tambaya ba. Za ka iya fadin wace cuta kake nufi da abin da kake son sani, misali alamomi, rigakafi ko adadin wadanda suka kamu?",
}
PERSONAL_NOTE = {
    "en": "This is general information, not a diagnosis. If you or someone else is unwell, please see a health worker.",
    "ha": "Wannan bayani ne na gaba daya, ba ganewar cuta ba. Idan kai ko wani yana jinya, da fatan za a ga ma'aikacin lafiya.",
}
DATA_NOTE = {
    "en": "Note: the most recent NCDC weekly report in this app is week {w} ({r}). For current information, call NCDC on 6232.",
    "ha": "Lura: rahoton NCDC na mako-mako na baya-bayan nan a wannan manhaja shi ne na mako na {w} ({r}). Don samun sabon bayani, a kira NCDC a 6232.",
}
SYSTEM = ("You are a public-health information assistant for people in Nigeria. "
          "Answer ONLY using the CONTEXT. Write 2 to 4 short sentences in plain, simple English that "
          "someone without medical training can understand. Always write numbers as digits (for example 6, not six). "
          "Avoid jargon; if you must use a technical term or abbreviation, explain it briefly. "
          "You may name medicines or vaccines that the CONTEXT mentions, but never give doses or a diagnosis; "
          "for personal health concerns, advise seeing a health worker. "
          "Write the way a community health worker talks to a neighbour: one idea per sentence, each sentence under 15 words, "
          "active voice, everyday words (say germs, not pathogens; spread, not transmission), no brackets, "
          "no abbreviations except NCDC. "
          "If the CONTEXT does not contain the answer, reply exactly: I don't know.")
EXAMPLES = [
    "What are the symptoms of malaria?",
    "How many Lassa fever deaths were recorded in week 20 of 2026?",
    "Who should a suspected Lassa fever case be reported to?",
    "Yaya ake kamuwa da kwalara?",
    "Mutum nawa ne suka mutu sakamakon zazzabin Lassa a mako na 20 na 2026?",
]


# =====================================================================================
# 3. LOAD DATA AND MODELS (once per app start)
# =====================================================================================
@st.cache_resource
def load_everything():
    docs = [json.loads(l) for l in open("all_docs.jsonl", encoding="utf-8")]
    D = np.load("bge_m3_docs.npy").astype("float32")
    counts = {(int(r["year"]), int(r["week"]), r["disease"]): r
              for r in csv.DictReader(open("counts.csv", encoding="utf-8"))}
    cfg = json.load(open("pipeline_config.json"))

    qwen_tok = AutoTokenizer.from_pretrained(f"{CACHE}/qwen2.5-7b-4bit")
    qwen = AutoModelForCausalLM.from_pretrained(f"{CACHE}/qwen2.5-7b-4bit", device_map={"": 0})
    m3 = SentenceTransformer(f"{CACHE}/bge-m3", device="cuda").half()
    m3.max_seq_length = 512
    nllb_tok = AutoTokenizer.from_pretrained(f"{CACHE}/nllb-600M")
    nllb = AutoModelForSeq2SeqLM.from_pretrained(f"{CACHE}/nllb-600M").half().to("cuda")
    asr = pipeline("automatic-speech-recognition", model=f"{CACHE}/whisper-medium-hf", device=0, torch_dtype=torch.float16)
    tts = VitsModel.from_pretrained(f"{CACHE}/mms-tts-hau")
    tts_tok = AutoTokenizer.from_pretrained(f"{CACHE}/mms-tts-hau")
    return docs, D, counts, cfg, m3, nllb_tok, nllb, qwen_tok, qwen, asr, tts, tts_tok

st.set_page_config(page_title="Hausa-English Health Assistant", page_icon="🩺")
st.title("🩺 Hausa-English Health Assistant")
st.caption("Answers only from NCDC reports, NCDC advisories and WHO fact sheets — shows its sources, "
           "and says when it doesn't know.")

with st.spinner("Loading models (first start takes 3–5 minutes)..."):
    docs, D, COUNTS, cfg, m3, nllb_tok, nllb, qwen_tok, qwen, asr, tts, tts_tok = load_everything()
THRESH = cfg["threshold"]
AVAILABLE = {(y, w) for (y, w, _) in COUNTS}
LATEST = max(AVAILABLE)
DOC_TYPE = np.array([d.get("doc_type") for d in docs])
DOC_YEAR = np.array([d.get("year") or 0 for d in docs])
DOC_WEEK = np.array([d.get("week") or 0 for d in docs])


# =====================================================================================
# 4. HOW OLD IS THE DATA (shown with every "latest" answer)
# =====================================================================================
DATA_START = _dt.date.fromisocalendar(LATEST[0], LATEST[1], 1)      # NCDC weeks run Monday to Sunday
DATA_END = DATA_START + _dt.timedelta(days=6)
DATA_AGE = (_dt.date.today() - DATA_END).days
_HA_MONTHS = ["Janairu", "Faburairu", "Maris", "Afrilu", "Mayu", "Yuni", "Yuli",
              "Agusta", "Satumba", "Oktoba", "Nuwamba", "Disamba"]

def data_range(lang):
    a, b = DATA_START, DATA_END
    if lang == "ha":
        m = lambda d: _HA_MONTHS[d.month - 1]
        return (f"daga {a.day} zuwa {b.day} ga {m(b)}, {b.year}" if a.month == b.month
                else f"daga {a.day} ga {m(a)} zuwa {b.day} ga {m(b)}, {b.year}")
    return (f"{a.day} to {b.day} {b:%B %Y}" if a.month == b.month else f"{a.day} {a:%B} to {b.day} {b:%B %Y}")

def stale_note(res, lang):
    if res.get("recent") or res.get("route") == "missing_week":
        return DATA_NOTE[lang].format(w=LATEST[1], r=data_range(lang))
    return ""


# =====================================================================================
# 5. TRANSLATION (NLLB, one sentence at a time, disease names and numbers protected)
# =====================================================================================
def words_to_digits(text):
    return re.sub(r"\b(" + "|".join(WORDS2NUM) + r")\b", lambda m: WORDS2NUM[m.group(1).lower()], text, flags=re.I)

def _protect(text, pairs):
    """Swap protected terms for placeholders like ZQ0Q so the translator can't change them."""
    slots = []
    for pat, rep in sorted(pairs, key=lambda p: -len(p[0])):
        def sub(m):
            slots.append(rep); return f" ZQ{len(slots)-1}Q "
        text = re.sub(rf"\b{re.escape(pat)}\b", sub, text, flags=re.I)
    return text, slots

def _restore(text, slots):
    """Put protected terms back; also count placeholders the translator lost."""
    missing = 0
    for i, rep in enumerate(slots):
        new = re.sub(rf"\s*ZQ\s*{i}\s*Q\s*", f" {rep} ", text, flags=re.I)
        missing += new == text
        text = new
    text = re.sub(r"\s+([.,?!;:])", r"\1", re.sub(r"\s+", " ", text)).strip()
    return (text[:1].upper() + text[1:]) if text else text, missing

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

def split_sentences(text):
    parts = [p.strip() for p in _SENT_END.split(text.strip()) if p.strip()]
    return parts or [text.strip()]

def _nllb_translate_raw(text, src, tgt):
    """NLLB drops sentences from long inputs, so translate one sentence at a time.
    Returns (text, complete); complete is False if any sentence came back empty or far too short."""
    if not text.strip():
        return text, True
    sents = split_sentences(text)
    nllb_tok.src_lang = src
    inputs = nllb_tok(sents, return_tensors="pt", padding=True).to(nllb.device)
    with torch.no_grad():
        out = nllb.generate(**inputs, forced_bos_token_id=nllb_tok.convert_tokens_to_ids(tgt),
                            max_length=256, num_beams=4, no_repeat_ngram_size=3)
    outs = [o.strip() for o in nllb_tok.batch_decode(out, skip_special_tokens=True)]
    complete = len(outs) == len(sents) and all(o and len(o) >= 0.5 * len(x) for x, o in zip(sents, outs))
    return " ".join(outs), complete

@st.cache_data(show_spinner=False, max_entries=5000)
def nllb_translate_checked(text, src, tgt):          # identical inputs are translated only once
    return _nllb_translate_raw(text, src, tgt)

def nllb_translate(text, src, tgt):
    return nllb_translate_checked(text, src, tgt)[0]

def ha_to_en(text):
    pairs = HA_TERMS + [(v, en) for variants, ha, en in GLOSSARY if ha is None for v in variants]
    prot, slots = _protect(text, pairs)
    return _restore(nllb_translate(prot, "hau_Latn", "eng_Latn"), slots)[0]

def en_to_ha(text):
    """Returns (hausa_text, ok). ok is False if a protected term, number or sentence may be missing."""
    text = words_to_digits(text)
    required = list(dict.fromkeys(rep for pat, rep in TERM_PAIRS_EN2HA
                                  if re.search(rf"\b{re.escape(pat)}\b", text, re.I))) + re.findall(NUM_RE, text)
    prot, slots = _protect(text, TERM_PAIRS_EN2HA)
    def num_sub(m):
        slots.append(m.group(0)); return f" ZQ{len(slots)-1}Q "
    prot = re.sub(NUM_RE, num_sub, prot)
    t1, complete1 = nllb_translate_checked(prot, "eng_Latn", "hau_Latn")
    out1, miss = _restore(t1, slots)
    if miss == 0 and complete1:
        return out1, True
    # fallback: write the Hausa terms straight into the English and translate again
    direct = text
    for pat, rep in sorted(TERM_PAIRS_EN2HA, key=lambda p: -len(p[0])):
        direct = re.sub(rf"\b{re.escape(pat)}\b", rep, direct, flags=re.I)
    t2, complete2 = nllb_translate_checked(direct, "eng_Latn", "hau_Latn")
    out2 = _restore(t2, [])[0]
    if complete2 and all(t.lower() in out2.lower() for t in required):
        return out2, True
    return out1, False


# =====================================================================================
# 6. RULE-BASED ROUTER (safety net, used only if the AI reading fails)
# =====================================================================================
def detect(text):
    t = text.lower()
    disease = next((d for term, d in TERM_LIST if re.search(rf"\b{re.escape(term)}\b", t)), None)
    week = re.search(r"\b(?:week|wk|makon?)\s*(?:na\s*)?(\d{1,2})\b", t)
    year = re.search(r"\b(20\d\d)\b", t)
    field = next((f for f, terms in FIELD_TERMS.items() if any(x in t for x in terms)), None)
    latest = bool(re.search(r"\b(this week|latest|most recent|wannan mako)\b", t))
    return disease, int(week.group(1)) if week else None, int(year.group(1)) if year else None, field, latest

def route(*texts):
    disease = week = year = field = None; latest = False
    for t in texts:
        d, w, y, f, l = detect(t)
        disease, week, year, field = disease or d, week or w, year or y, field or f
        latest = latest or l
    if latest and week is None:
        year, week = LATEST
    if week is not None and year is None:
        year = LATEST[0]
    if week is not None and (year, week) not in AVAILABLE:
        return {"route": "missing_week", "year": year, "week": week}
    if disease and week is not None and (year, week, disease) in COUNTS:
        return {"route": "count", "row": COUNTS[(year, week, disease)], "field": field}
    if week is not None:
        return {"route": "week_filtered", "year": year, "week": week}
    return {"route": "semantic"}


# =====================================================================================
# 7. AI QUESTION UNDERSTANDING
#    Qwen reads the question; code then checks that reading against the user's own words.
# =====================================================================================
KNOWN = ["Lassa Fever", "Cholera", "Measles", "Mpox", "Yellow Fever", "Cerebrospinal Meningitis",
         "Acute Flaccid Paralysis", "Coronavirus Disease", "Diphtheria", "Influenza",
         "Malaria", "Typhoid", "Ebola", "HMPV", "HIV", "Tuberculosis", "Dengue", "Chikungunya"]
INTENTS = {"numbers", "info", "advisory", "personal", "offtopic", "unclear"}
COUNT_NAME = {"Influenza": "National Influenza Sentinel Surveillance"}
COUNT_DISEASES = {d for (_, _, d) in COUNTS}
ANCHOR_THRESH = 0.55    # only when the user names a disease and the top document is about it, or names NCDC

# ---- the user's own words: disease, week, year (read by code, not by the AI) ----
_ALIASES = {}
for _d, _ts in DISEASE_TERMS.items():
    _ALIASES.setdefault("Influenza" if _d.startswith("National Influenza") else _d, []).extend(_ts)
_ALIASES.update({"Malaria": ["malaria", "zazzabin cizon sauro"], "Typhoid": ["typhoid"],
                 "Ebola": ["ebola"], "HMPV": ["hmpv", "metapneumovirus"],
                 "HIV": ["hiv", "hiv/aids", "kanjamau", "ƙanjamau"], "Tuberculosis": ["tuberculosis", "tb", "tarin fuka"],
                 "Dengue": ["dengue"], "Chikungunya": ["chikungunya"]})
_ALIAS_LIST = sorted(((t, d) for d, ts in _ALIASES.items() for t in ts), key=lambda x: -len(x[0]))

def _has(text, term):
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text.lower()) is not None

def text_disease(s):
    return next((d for t, d in _ALIAS_LIST if _has(s, t)), None)

def alias_in(s, d):
    return any(_has(s, t) for t in _ALIASES.get(d, [d.lower()]))

def text_week(s):
    s = s.lower()
    for p in (r"\bweek\s*(?:no\.?\s*)?(\d{1,2})\b", r"\bwk\.?\s*(\d{1,2})\b",
              r"\bw(\d{1,2})\b", r"\b(\d{1,2})(?:st|nd|rd|th)\s+week\b",
              r"\b(\d{1,2})\s*,\s*20[12]\d\b"):
        m = re.search(p, s)
        if m and 1 <= int(m.group(1)) <= 53:
            return int(m.group(1))
    return None

def text_year(s):
    m = re.search(r"\b(20[12]\d)\b", s)
    return int(m.group(1)) if m else None

def _words(q_en, orig):
    return q_en if orig == q_en else f"{orig} {q_en}"

# ---- cue words that check or correct the AI's reading ----
COUNT_CUE = re.compile(r"\b(cases?|deaths?|died|dead|fatalit\w*|numbers?|nums?|counts?|situation|outbreak|"
                       r"reports?|reported|suspected|confirmed|stats?|statistics|figures?|tally|how many|nawa|adadin)\b")
SITUATION = re.compile(r"\b(what'?s up|whats up|wazzup|situation|going on|the deal|how bad|status|stats?|"
                       r"statistics|figures?|tally|trend\w*)\b")
GUIDE_CUE = re.compile(r"\b(sympt\w*|symtom\w*|signs?|causes?|caused|prevent\w*|avoid\w*|treat\w*|cure\w*|vaccin\w*|"
                       r"spread\w*|transmi\w*|protect\w*|how does|how do|how is|how can)\b")
STRICT_ADV = re.compile(r"\b(ncdc|advice|advis\w*|announce\w*|warning|statement|guidance|guidelines?|"
                        r"alert|news|updates?)\b")
ADVISORY_CUE = re.compile(r"\b(ncdc|advice|advis\w*|announce\w*|warning|news|update\w*|latest|recent|newest|"
                          r"statement|guidance|guidelines?|alert)\b")
RECENTW = re.compile(r"\b(latest|current|currently|now|right now|lately|this week|recent|today)\b")
DURATION = re.compile(r"\b(how long|how (?:quick\w*|fast|swift\w*|soon)|duration|incubation|how many days|lasts? for|last(?:s|ing)? \w+ days)\b")
REPORT_CUE = re.compile(r"\b(report(?:ed|ing)?\s+to(?!\s+(?:have|be|had|has)\b)|who\s+(?:should|to|do)\s+(?:i\s+|we\s+)?(?:report|inform|notify|tell|call)|(?:should|be)\s+(?:informed|notified))\b")
FOLLOW = re.compile(r"^\s*(and|also|what about|how about|what of|then|so|lets? continue|let's continue|continue|okay|ok|now|next)\b|\b(it|its|them|those|there|the same)\b")

# ---- several diseases in one question, and follow-up questions ----
def named_diseases(text):
    hits = {}
    for t, d in _ALIAS_LIST:
        m = re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text.lower())
        if m and (d not in hits or m.start() < hits[d]):
            hits[d] = m.start()
    return [d for d, _ in sorted(hits.items(), key=lambda x: x[1])]

def only_disease(text, keep):
    for t, d in _ALIAS_LIST:
        if d != keep:
            text = re.sub(rf"(?:(?:\band\b|\bor\b|\bda\b|\bkuma\b|&|,)\s*)?(?<!\w){re.escape(t)}(?!\w)"
                          rf"(?:\s*(?:\band\b|&|,)(?=\s))?", "", text, flags=re.I)
    return re.sub(r"\s{2,}", " ", text).strip()

def is_followup(q_en, orig):
    words = _words(q_en, orig)
    if text_disease(words):                       # the user named a disease: not a follow-up
        return False
    lw = q_en.lower()
    cued = bool(COUNT_CUE.search(lw) or GUIDE_CUE.search(lw) or ADVISORY_CUE.search(lw) or text_week(words))
    return bool(FOLLOW.search(lw)) or (len(lw.split()) <= 20 and cued)

# ---- the AI reading (Qwen, greedy, JSON only) ----
INTERP_SYS = f"""You analyse a question about public health in Nigeria. Output ONLY a JSON object with these keys:
"intent": one of
  "numbers" (asks how many cases or deaths, or about the current situation or counts),
  "info" (asks about symptoms, spread, prevention, treatment, or what a disease is),
  "advisory" (asks what NCDC or health authorities advise, announce or say, or asks for news or updates),
  "personal" (describes someone's own symptoms and asks what it is or what to do),
  "offtopic" (not about disease or public health),
  "unclear" (too vague to tell what disease or what they want).
"disease": one of {KNOWN} or null. Expand abbreviations and slang ("dip" = Diphtheria, "flu" = Influenza, "polio" = Acute Flaccid Paralysis, "CSM" = Cerebrospinal Meningitis, "monkeypox" = Mpox).
"week": integer or null. Only if a specific week number is stated ("13th week", "W13", "wk 13" all mean 13).
"year": 4-digit integer or null.
"latest": true if the person wants the most recent, current or newest information or numbers.
"rewrite": the question as one clear, complete, standard English sentence, with slang and abbreviations expanded.
Never answer the question. Output JSON only."""

def qwen_chat(system, user, max_new=150):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = qwen_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = qwen_tok(text, return_tensors="pt").to(qwen.device)
    with torch.no_grad():
        out = qwen.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return qwen_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

_interp_cache = {}
def interpret_ai(q):
    if q in _interp_cache:
        return dict(_interp_cache[q]) if _interp_cache[q] else None
    raw = qwen_chat(INTERP_SYS, q, 150)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        j = json.loads(m.group(0))
        assert j.get("intent") in INTENTS
    except Exception:
        _interp_cache[q] = None
        return None
    digits = set(re.findall(r"\d+", q))
    week, year = j.get("week"), j.get("year")
    week = week if isinstance(week, int) and 1 <= week <= 53 and str(week) in digits else None
    year = year if isinstance(year, int) and 2015 <= year <= 2035 and str(year) in digits else None
    disease = j.get("disease") if j.get("disease") in KNOWN else None
    rewrite = j.get("rewrite") if isinstance(j.get("rewrite"), str) and len(j["rewrite"]) > 5 else q
    it = {"intent": j["intent"], "disease": disease, "week": week, "year": year,
          "latest": bool(j.get("latest")), "rewrite": rewrite}
    _interp_cache[q] = it
    return dict(it)

# ---- code checks the AI reading ----
def interpret(q_en, orig):
    it = interpret_ai(q_en)
    if it is None:
        return None
    words = _words(q_en, orig)
    td = text_disease(words)
    if td:                                          # the user's own words win over the AI's reading
        it["disease"] = td
        if not alias_in(it["rewrite"], td):
            it["rewrite"], it["rewrite_rejected"] = q_en, True
    if sorted(re.findall(r"\d+", it["rewrite"])) != sorted(re.findall(r"\d+", q_en)):
        it["rewrite"] = q_en                        # the AI may not add or change numbers
    it["week"] = text_week(words) or detect(orig)[1] or it["week"]
    it["year"] = text_year(words) or it["year"]
    if it["intent"] == "offtopic" and td:           # a named disease is never off-topic
        it["intent"] = "advisory" if ADVISORY_CUE.search(words.lower()) else "info"
    ql = words.lower()
    joined = (words + " " + it["rewrite"]).lower()
    cue, dur = bool(COUNT_CUE.search(joined)), bool(DURATION.search(joined))
    guide = bool(GUIDE_CUE.search(ql))
    sit, rec = bool(SITUATION.search(joined)), bool(RECENTW.search(joined))
    tracked = bool(it["disease"]) and COUNT_NAME.get(it["disease"], it["disease"]) in COUNT_DISEASES
    if it["intent"] == "numbers" and guide and it["disease"] and not it["week"] and not COUNT_CUE.search(ql):
        it["intent"] = "info"
    if it["intent"] == "advisory" and not ADVISORY_CUE.search(joined):
        it["intent"] = "info"
    if it["intent"] == "numbers" and ((not (cue or sit) and not (tracked and it["week"] and not guide)) or dur):
        it["intent"] = "info" if it["disease"] else it["intent"]
    elif (it["intent"] != "numbers" and it["disease"] and not dur and not guide
          and ((cue and (it["week"] or it["latest"] or rec)) or sit
               or (tracked and rec and not STRICT_ADV.search(ql))
               or (tracked and bool(it["week"])))):
        it["intent"] = "numbers"
    if REPORT_CUE.search(ql) and it["disease"] and it["intent"] in ("info", "numbers"):
        it["intent"], it["report"] = "advisory", True
    if it["intent"] == "advisory" and guide and not it.get("report"):
        it["both"] = True                           # advice + prevention: search advisories and WHO sheets
    return it

def route2(q_en, orig):
    words = _words(q_en, orig)
    it = interpret(q_en, orig)
    if it is None:                                  # safety net: the rule-based router
        r = route(orig, q_en) if orig != q_en else route(q_en)
        r["interp"] = None; r["fallback"] = True; r["words"] = words
        return r
    out = {"interp": it, "fallback": False, "words": words}
    intent, disease = it["intent"], it["disease"]
    if intent == "offtopic" or (intent == "unclear" and not disease):
        return {**out, "route": "clarify" if intent == "unclear" else "offtopic"}
    if disease and it["week"] and not GUIDE_CUE.search(words.lower()):
        y = it["year"] or LATEST[0]
        if (y, it["week"]) not in AVAILABLE:
            return {**out, "route": "missing_week", "year": y, "week": it["week"]}
    if intent == "numbers" and disease:
        d = COUNT_NAME.get(disease, disease)
        if d in COUNT_DISEASES:
            year, week = it["year"], it["week"]
            assumed = week is None
            if assumed:
                year, week = LATEST
            elif year is None:
                year = LATEST[0]
            if (year, week) not in AVAILABLE:
                return {**out, "route": "missing_week", "year": year, "week": week}
            row = COUNTS.get((year, week, d))
            if row:
                return {**out, "route": "count", "row": row, "assumed_latest": assumed}
    return {**out, "route": "semantic",
            "recent": it["latest"] or (intent == "advisory" and not it.get("report") and not it.get("both"))}


# =====================================================================================
# 8. RETRIEVAL
# =====================================================================================
def disease_match(d, doc_d):
    a, b = (d or "").lower(), (doc_d or "").lower()
    return bool(a) and bool(b) and (a in b or b in a)

def doc_date(d):
    try:
        if d.get("doc_type") == "advisory" and d.get("published"):
            m = re.search(r"(20\d\d)[-/](\d{1,2})[-/](\d{1,2})", str(d["published"]))
            if m:
                return _dt.date(int(m[1]), int(m[2]), int(m[3])).toordinal()
            from dateutil import parser as _p
            return _p.parse(str(d["published"])).date().toordinal()
        if d.get("year") and d.get("week"):
            return _dt.date.fromisocalendar(int(d["year"]), int(d["week"]), 1).toordinal()
    except Exception:
        pass
    return 0

def semantic_search(r, q_en):
    it = r.get("interp") or {}
    qv = m3.encode([it.get("rewrite", q_en)], normalize_embeddings=True)[0].astype("float32")
    raw = D @ qv
    if r["route"] == "week_filtered":               # only reached by the rule-based fallback
        mask = (DOC_TYPE == "surveillance") & (DOC_YEAR == r["year"]) & (DOC_WEEK == r["week"])
        raw = np.where(mask, raw, -1)
    boost = np.zeros(len(docs), dtype="float32")
    if it.get("disease"):
        boost += 0.05 * np.array([disease_match(it["disease"], d.get("disease")) for d in docs])
    if it.get("intent") == "advisory":
        boost += 0.05 * (DOC_TYPE == "advisory")
    elif it.get("intent") in ("info", "personal"):
        boost += 0.03 * (DOC_TYPE == "guidance")
    if it.get("both"):
        boost += 0.03 * (DOC_TYPE == "guidance")
    adj = raw + boost
    order = np.argsort(-adj)
    top = order[:4]
    if r.get("recent"):                             # "latest" questions: newest relevant documents first
        pool = [j for j in order[:12] if raw[j] >= ANCHOR_THRESH and adj[j] >= adj[order[0]] - 0.05]
        if pool:
            top = np.array(sorted(pool, key=lambda j: doc_date(docs[j]), reverse=True)[:4])
    score = float(raw[top[0]])                      # abstention uses the UNBOOSTED similarity
    words = r.get("words", q_en)
    anchored = bool(text_disease(words)) and disease_match(it.get("disease"), docs[top[0]].get("disease"))
    ncdc = "ncdc" in words.lower() and docs[top[0]].get("doc_type") == "advisory"
    thresh = ANCHOR_THRESH if (anchored or ncdc) else THRESH
    return {"abstained": score < thresh, "top": top, "score": score, "thresh": thresh}

_INTENT_LABEL = {"numbers": "case numbers", "info": "general information", "advisory": "NCDC advice and updates",
                 "personal": "a personal health concern (general information only)"}
def understood(r):
    it = r.get("interp")
    if not it or r["route"] in ("offtopic", "clarify"):
        return None
    what = it["disease"] or "a health topic"
    if r["route"] == "count":
        row = r["row"]
        when = f"week {row['week']} of {row['year']}" + (" (latest available)" if r.get("assumed_latest") else "")
        return f"{what} - case numbers, {when}"
    if r["route"] == "missing_week":
        return f"{what} - week {r['week']} of {r['year']}"
    s = f"{what} - {_INTENT_LABEL.get(it['intent'], 'general information')}"
    return s + (", most recent" if r.get("recent") else "")


# =====================================================================================
# 9. ANSWERING
# =====================================================================================
def label(d):
    if d.get("doc_type") == "guidance":
        return f"WHO fact sheet — {d['disease']} — {d['section']}"
    if d.get("doc_type") == "advisory":
        return f"NCDC advisory — {d['section']} ({d['published']})"
    return f"NCDC weekly report — Week {d['week']}, {d['year']} — {d['disease']}"

def count_context(row):
    v = lambda k: row[k] if row[k] not in ("", "None") else "not reported"
    ctx = (f"NCDC Weekly Epidemiological Report, week {row['week']} of {row['year']}, {row['disease']}: "
           f"suspected cases {v('suspected')}, confirmed cases {v('confirmed')}, deaths {v('deaths')}, "
           f"states affected {v('states')}, local government areas affected {v('lgas')}.")
    if row["ytd_confirmed"] not in ("", "None"):
        ctx += (f" Year to date (week 1 to {row['week']}): suspected {row['ytd_suspected']}, confirmed "
                f"{row['ytd_confirmed']}, deaths {row['ytd_deaths']}, case fatality rate {row['ytd_cfr']}%.")
    return ctx

def count_answer_ha(row):
    """Hausa count answers come from a fixed template, never from the translator."""
    dis = next((ha or en for variants, ha, en in GLOSSARY
                if any(v in row["disease"].lower() for v in variants)), row["disease"])
    v = lambda k: int(row[k]) if row[k] not in ("", "None") else None
    sus, conf, deaths, states, lgas = (v(k) for k in ("suspected", "confirmed", "deaths", "states", "lgas"))
    when = f"A mako na {row['week']} na shekarar {row['year']}"
    if not sus and not conf:
        s = f"{when}, ba a samu rahoton wanda ake zargin ya kamu da {dis} ba."
    else:
        s = f"{when}, an samu mutum {sus} da ake zargin sun kamu da {dis}"
        s += f", kuma an tabbatar da mutum {conf}." if conf else ", amma ba a tabbatar da ko daya ba."
        if states and lgas:
            s += f" An samu cutar a jihohi {states} da kananan hukumomi {lgas}."
    if deaths is not None:
        s += " Babu wanda ya mutu." if deaths == 0 else f" Mutum {deaths} sun mutu."
    return s

def count_answer_en(row):
    v = lambda k: int(row[k]) if row[k] not in ("", "None") else None
    sus, conf, deaths, states, lgas = (v(k) for k in ("suspected", "confirmed", "deaths", "states", "lgas"))
    when = f"In week {row['week']} of {row['year']}"
    if not sus and not conf:
        out = f"{when}, no suspected cases of {row['disease']} were reported."
    else:
        out = f"{when}, {sus or 0} suspected cases of {row['disease']} were reported"
        out += f", and {conf} were confirmed." if conf else ", but none was confirmed."
        if states and lgas:
            out += f" Cases came from {states} states and {lgas} local government areas."
    if deaths is not None:
        out += " No deaths were recorded." if deaths == 0 else f" {deaths} deaths were recorded."
    return out

def generate(question_en, context, hint=""):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question_en}{hint}"}]
    text = qwen_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = qwen_tok(text, return_tensors="pt").to(qwen.device)
    with torch.no_grad():
        out = qwen.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.05)
    return qwen_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def _answer_one(question, lang, ctx=None):
    """Answer a question about one disease (or none)."""
    t0 = time.time()
    q_en = ha_to_en(question) if lang == "ha" else question
    followed = False
    if ctx and ctx.get("disease") and is_followup(q_en, question):
        lw = q_en.lower(); extra = f" (regarding {ctx['disease']}"
        if ctx.get("week") and not text_week(_words(q_en, question)) and not RECENTW.search(lw) and COUNT_CUE.search(lw):
            extra += f", week {ctx['week']} of {ctx['year']}"
        q_en += extra + ")"; followed = True
    r = route2(q_en, question)
    it = r.get("interp") or {}
    res = {"route": r["route"], "answer_en": None, "abstained": False, "translation_ok": True,
           "sources": [], "score": None, "q_en": q_en, "understood": understood(r),
           "note": PERSONAL_NOTE[lang] if it.get("intent") == "personal" else None,
           "ai_fallback": bool(r.get("fallback")), "followup": followed,
           "recent": bool(r.get("recent") or r.get("assumed_latest"))}

    if r["route"] == "missing_week":
        res["abstained"] = True
        res["answer"] = MISSING[lang].format(w=r["week"], y=r["year"], lw=LATEST[1], ly=LATEST[0])
    elif r["route"] in ("offtopic", "clarify"):
        res["abstained"] = True
        res["answer"] = (OFFTOPIC if r["route"] == "offtopic" else CLARIFY)[lang]
    elif r["route"] == "count":
        row = r["row"]
        res["sources"] = [(f"NCDC weekly report — Week {row['week']}, {row['year']} — {row['disease']}",
                           row["source_url"])]
        res["score"] = 1.0
        if lang == "ha":
            res["answer"] = count_answer_ha(row)
        else:
            field = detect(question)[3] or detect(q_en)[3]
            hint = "" if field else "\n(The question may mean suspected or confirmed cases — give both numbers.)"
            res["answer"] = res["answer_en"] = generate(it.get("rewrite", q_en), count_context(row), hint)
    else:
        s = semantic_search(r, q_en)
        res["score"] = s["score"]
        if s["abstained"]:
            res["abstained"] = True
        else:
            top = s["top"]
            context = "\n\n".join(f"[{label(docs[j])}]\n{docs[j]['text']}" for j in top)
            en = generate(it.get("rewrite", q_en), context)
            if en.lower().startswith("i don't know"):
                res["abstained"] = True
            else:
                res["answer_en"] = en
                res["sources"] = [(label(docs[j]), docs[j].get("source_url")) for j in top]
                if lang == "ha":
                    res["answer"], res["translation_ok"] = en_to_ha(en)
                else:
                    res["answer"] = en

    if res["abstained"] and r["route"] not in ("missing_week", "offtopic", "clarify"):
        res["answer"], res["sources"] = ABSTAIN[lang], []
    res["seconds"] = round(time.time() - t0, 1)

    # keep the answer in both languages where it is exact, so the language button doesn't re-translate
    res["lang"] = lang
    T = {lang: res["answer"]}
    if r["route"] == "missing_week":
        T = {l: MISSING[l].format(w=r["week"], y=r["year"], lw=LATEST[1], ly=LATEST[0]) for l in ("en", "ha")}
    elif r["route"] in ("offtopic", "clarify"):
        T = {l: (OFFTOPIC if r["route"] == "offtopic" else CLARIFY)[l] for l in ("en", "ha")}
    elif res["abstained"]:
        T = {l: ABSTAIN[l] for l in ("en", "ha")}
    elif r["route"] == "count":
        T["ha"] = count_answer_ha(r["row"])
        T["en"] = res["answer_en"] or count_answer_en(r["row"])
    elif res.get("answer_en"):
        T["en"] = res["answer_en"]
    res["texts"] = T
    _row = r.get("row")
    res["ctx"] = {"disease": it.get("disease"), "week": int(_row["week"]) if _row else None,
                  "year": int(_row["year"]) if _row else None}

    if LOG_INTERACTIONS:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": question, "lang": lang,
                                "q_en": q_en, "route": res["route"], "intent": it.get("intent"),
                                "score": res["score"], "abstained": res["abstained"],
                                "translation_ok": res["translation_ok"], "answer": res["answer"]},
                               ensure_ascii=False) + "\n")
    return res

def answer(question, lang, ctx=None):
    """Answer a question; questions naming 2-3 diseases are answered disease by disease."""
    ds = named_diseases(question)[:3]
    if not ds and ctx and len(ctx.get("diseases") or []) >= 2:       # follow-up after a multi-disease answer
        q_chk = ha_to_en(question) if lang == "ha" else question
        if not is_followup(q_chk, question):
            return _answer_one(question, lang, ctx)
        ds = list(ctx["diseases"])
        parts = [(d, _answer_one(question, lang, {"disease": d, "week": None, "year": None})) for d in ds]
    elif len(ds) < 2:
        return _answer_one(question, lang, ctx)
    else:
        parts = [(d, _answer_one(only_disease(question, d), lang, ctx)) for d in ds]
    return {
        "route": "multi", "parts": parts, "lang": lang,
        "abstained": all(r["abstained"] for _, r in parts),
        "translation_ok": all(r["translation_ok"] for _, r in parts),
        "score": None,
        "answer": "\n\n".join(f"{d}: {r['answer']}" for d, r in parts),
        "answer_en": "\n\n".join(f"{d}: {r['answer_en']}" for d, r in parts if r.get("answer_en")) or None,
        "sources": list(dict.fromkeys(x for _, r in parts for x in r["sources"])),
        "understood": " | ".join(r["understood"] for _, r in parts if r.get("understood")) or None,
        "note": next((r["note"] for _, r in parts if r.get("note")), None),
        "ai_fallback": any(r["ai_fallback"] for _, r in parts),
        "followup": any(r["followup"] for _, r in parts),
        "recent": any(r.get("recent") or r["route"] == "missing_week" for _, r in parts),
        "seconds": round(sum(r["seconds"] for _, r in parts), 1),
        "q_en": " / ".join(r["q_en"] for _, r in parts),
        "ctx": {"disease": None, "diseases": ds, "week": None, "year": None},
    }

def answer_in(res, target):
    """(text, translation_ok) of an answer in the other language; translates only when needed."""
    if res.get("parts"):
        outs = [(d, answer_in(r, target)) for d, r in res["parts"]]
        return "\n\n".join(f"{d}: {t}" for d, (t, _) in outs), all(ok for _, (_, ok) in outs)
    T = res["texts"]
    OK = res.setdefault("ok", {res["lang"]: res["translation_ok"]})
    if target not in T:
        if target == "ha":
            T["ha"], OK["ha"] = en_to_ha(T["en"])
        else:
            T["en"], OK["en"] = (res.get("answer_en") or T[res["lang"]]), True
    return T[target], OK.get(target, True)


# =====================================================================================
# 10. SPEECH OUTPUT
#     Neither voice can read digits or acronyms, so both become words first.
#     English uses the cloned voice if voice_en_ref.wav exists; otherwise the MMS English voice.
# =====================================================================================
@st.cache_resource
def load_tts_en():
    return (VitsModel.from_pretrained(f"{CACHE}/mms-tts-eng"),
            AutoTokenizer.from_pretrained(f"{CACHE}/mms-tts-eng"))

# ---- numbers as words (Hausa words need a native speaker's check) ----
_HA_ONES = ["sifiri", "ɗaya", "biyu", "uku", "huɗu", "biyar", "shida", "bakwai", "takwas", "tara"]
_HA_TENS = {2: "ashirin", 3: "talatin", 4: "arba'in", 5: "hamsin", 6: "sittin", 7: "saba'in", 8: "tamanin", 9: "casa'in"}

def ha_number(n):
    if n < 10:
        return _HA_ONES[n]
    if n < 20:
        return "goma" if n == 10 else f"goma sha {_HA_ONES[n - 10]}"
    if n < 100:
        t, o = divmod(n, 10)
        return _HA_TENS[t] + (f" da {_HA_ONES[o]}" if o else "")
    for size, word in ((10**6, "miliyan"), (1000, "dubu"), (100, "ɗari")):
        if n >= size:
            q, r = divmod(n, size)
            head = word if q == 1 else f"{word} {ha_number(q)}"
            return head + (f" da {ha_number(r)}" if r else "")

_NUMW = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
PHONE_LINES = ("6232",)                 # read digit by digit (NCDC toll-free line)

def _en_number(s):
    try:
        from num2words import num2words
        return num2words(float(s) if "." in s else int(s))
    except Exception:
        return " ".join("zero one two three four five six seven eight nine".split()[int(c)] for c in s if c.isdigit())

def spoken_numbers(text, lang):
    if lang == "ha":
        def say(x):
            whole, _, dec = x.replace(",", "").partition(".")
            return ha_number(int(whole)) + (" ɗigo " + " ".join(_HA_ONES[int(c)] for c in dec) if dec else "")
        digit, pct = (lambda c: _HA_ONES[int(c)]), (lambda x: f"kashi {say(x)} cikin ɗari")
    else:
        say = lambda x: _en_number(x.replace(",", ""))
        digit, pct = (lambda c: _en_number(c)), (lambda x: f"{say(x)} percent")
    for p in PHONE_LINES:
        text = re.sub(rf"\b{p}\b", " ".join(digit(c) for c in p), text)
    text = re.sub(rf"({_NUMW.pattern})\s*%", lambda m_: pct(m_.group(1)), text)
    return _NUMW.sub(lambda m_: say(m_.group(0)), text)

# ---- acronyms letter by letter (NCDC -> "en see dee see") ----
_LETTERS = {
    "en": dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "ay bee see dee ee ef gee aitch eye jay kay el em en oh pee cue ar ess tee you vee double-you ex why zed".split())),
    "ha": dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "e bi si di i ef ji eci ai je ke el em en o pi kiyu a es ti yu bi dabilyu eks wai zed".split())),
}
SAY_AS_WORD = {"COVID", "AIDS", "UNICEF", "NAFDAC", "NATO", "LASSA"}   # LASSA: in case a source writes the name in capitals

def spell_acronyms(text, lang):
    def sp(m):
        w = m.group(0)
        return w if w in SAY_AS_WORD else " ".join(_LETTERS[lang].get(c, c) for c in w)
    return re.sub(r"\b[A-Z]{2,6}\b", sp, text)

# ---- cloned English voice (F5-TTS, zero-shot from a short recording) ----
CLONE_REF = "voice_en_ref.wav"
CLONE_TEXT = "Wash your hands with soap and clean water, and visit a health facility if you have a fever."

@st.cache_resource(show_spinner="Loading your voice (first time only)...")
def load_clone_en():
    try:
        from f5_tts.api import F5TTS
        free = torch.cuda.mem_get_info()[0] / 1e9
        return F5TTS(model="F5TTS_v1_Base",
                     ckpt_file=f"{CACHE}/f5-tts/F5TTS_v1_Base/model_1250000.safetensors",
                     vocab_file=f"{CACHE}/f5-tts/F5TTS_v1_Base/vocab.txt",
                     vocoder_local_path=f"{CACHE}/vocos-mel-24khz",
                     device="cuda" if free > 2.5 else "cpu")
    except Exception as e:
        print("voice clone unavailable, using the default English voice:", e)
        return None

def clone_speak(f5, text):
    speed = float(st.session_state.get("speed", 0.8)) / 0.8     # slider at 0.8 = natural pace
    wavs, sr = [], 24000
    for sent in [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]:
        wav, sr, _ = f5.infer(ref_file=CLONE_REF, ref_text=CLONE_TEXT, gen_text=sent,
                              speed=speed, seed=0, show_info=lambda *a, **k: None)
        wavs.append(np.asarray(wav, dtype="float32"))
        wavs.append(np.zeros(int(0.5 * sr), dtype="float32"))          # pause between sentences
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, rate=sr, data=np.concatenate(wavs))
    return buf.getvalue()

def speak_lang(text, lang):
    """Return WAV bytes of the text spoken in Hausa or English."""
    text = re.sub(r"[*_#`>]", "", text)
    text = spell_acronyms(text, lang)
    text = spoken_numbers(text, lang)
    if lang == "en" and os.path.exists(CLONE_REF):
        f5 = load_clone_en()
        if f5 is not None:
            return clone_speak(f5, text)
    model, tok = (tts, tts_tok) if lang == "ha" else load_tts_en()
    model.speaking_rate = float(st.session_state.get("speed", 0.8))
    model.noise_scale_duration = 0.5              # steadier word timing (default 0.8)
    torch.manual_seed(0)                          # same text -> same audio
    SENT_PAUSE, COMMA_PAUSE = 0.7, 0.3            # seconds of silence after a full stop / a comma
    wavs, sr = [], model.config.sampling_rate
    for sent in [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]:
        parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", sent) if p.strip()]
        merged = []                               # don't pause after a fragment of 1-2 words
        for p in parts:
            if merged and len(merged[-1].split()) < 3:
                merged[-1] += " " + p
            else:
                merged.append(p)
        for i, clause in enumerate(merged):
            with torch.no_grad():
                wavs.append(model(**tok(clause, return_tensors="pt")).waveform.squeeze().cpu().numpy())
            gap = SENT_PAUSE if i == len(merged) - 1 else COMMA_PAUSE
            wavs.append(np.zeros(int(gap * sr), dtype="float32"))
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, rate=sr, data=np.concatenate(wavs).astype("float32"))
    return buf.getvalue()

def wav_to_mp3(wav_bytes):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "mp3", "-b:a", "96k", "pipe:1"],
                       input=wav_bytes, capture_output=True)
    return p.stdout if p.returncode == 0 and p.stdout else None


# =====================================================================================
# 11. USER INTERFACE
# =====================================================================================
for _k, _v in {"messages": [], "pending": None, "ctx": None, "nonce": 0}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

def clear_all():
    st.session_state.messages, st.session_state.pending, st.session_state.ctx = [], None, None
    st.session_state.nonce += 1                     # also resets the voice recorder and uploader

with st.sidebar:
    st.subheader("ℹ️ About")
    st.write(f"NCDC weekly data up to **week {LATEST[1]}, {LATEST[0]}** ({data_range('en')})")
    if DATA_AGE > 42:
        st.warning(f"This data is {DATA_AGE // 7} weeks old, so recent numbers may be out of date.")
    st.write("Covers NCDC weekly disease counts, NCDC public advisories, and WHO fact sheets "
             "on 16 diseases including Lassa fever, cholera, malaria, measles, HIV and TB.")
    st.caption("For numbers, ask about a specific week, e.g. \"week 20 of 2026\".")
    st.subheader("💡 Try asking")
    for q in EXAMPLES:
        st.caption(f"• {q}")
    st.divider()
    st.slider("Voice speed / Saurin murya", 0.6, 1.2, 0.8, 0.05, key="speed")
    st.checkbox("🔊 Read answers aloud automatically", key="autospeak")
    st.button("🗑️ Clear conversation", on_click=clear_all, use_container_width=True)

lang_label = st.radio("Language / Harshe", ["English", "Hausa"], horizontal=True)
lang = "ha" if lang_label == "Hausa" else "en"
n = st.session_state.nonce

# ---- voice input (collapsed by default) ----
with st.expander("🎙️ Ask by voice / Tambaya da murya"):
    vsrc = st.radio("Input", ["🎙️ Record", "📁 Upload"], horizontal=True, key=f"vsrc{n}")
    audio_bytes, audio_fmt = None, "audio/wav"
    if vsrc == "🎙️ Record":
        audio = mic_recorder(start_prompt="🎙️ Start recording", stop_prompt="⏹️ Stop", key=f"mic{n}", format="wav")
        if audio:
            audio_bytes = audio["bytes"]
    else:
        f = st.file_uploader("Upload a voice question", type=["wav", "mp3", "m4a", "webm", "ogg"], key=f"up{n}")
        if f:
            audio_bytes = f.read()
            audio_fmt = f.type or "audio/wav"
    if audio_bytes:
        st.audio(audio_bytes, format=audio_fmt)
        st.caption(f"Recording size: {len(audio_bytes) / 1024:.0f} KB")
        c1, c2 = st.columns(2)
        send = c1.button("Send voice question", key=f"vsend{n}", use_container_width=True)
        discard = c2.button("Clear recording", key=f"vclear{n}", use_container_width=True)
        if discard:
            st.session_state.nonce += 1
            st.rerun()
        if send:
            with open("uploaded_question.audio", "wb") as fh:
                fh.write(audio_bytes)
            with st.spinner("Transcribing..."):
                heard = asr("uploaded_question.audio", chunk_length_s=30,
                            generate_kwargs={"language": "hausa" if lang == "ha" else "english", "task": "transcribe"})["text"].strip()
            if heard:
                st.session_state.messages.append({"role": "user", "text": heard, "voice": True, "clip": audio_bytes, "fmt": audio_fmt})
                st.session_state.pending = {"text": heard, "lang": lang}
                st.session_state.nonce += 1
                st.rerun()
            else:
                st.warning("Couldn't make out any speech — please try again closer to the microphone.")

# ---- one answer in the conversation ----
def show_answer(m, idx):
    res = m["res"]
    view = m.get("view", m["lang"])
    text, ok = (res["answer"], res["translation_ok"]) if view == m["lang"] else answer_in(res, view)
    (st.warning if res["abstained"] else st.success)(text)
    if res.get("note"):
        st.info(PERSONAL_NOTE[view])
    stale = stale_note(res, view)
    if stale:
        st.warning(stale)
    if not res["abstained"] and not ok and view == "ha":
        st.info("The Hausa translation may be incomplete — here is the English answer:\n\n" + answer_in(res, "en")[0])
    clip = m.setdefault("audio", {}).get(view)
    if clip:
        st.audio(clip, format="audio/wav")
        mp3 = m.setdefault("mp3", {}).get(view)
        if mp3 is None:
            mp3 = m["mp3"][view] = wav_to_mp3(clip) or b""
        if mp3:
            st.download_button("⬇️ Download MP3", mp3, file_name=f"answer_{idx + 1}_{view}.mp3",
                               mime="audio/mpeg", key=f"dl{idx}")
        else:
            st.caption("MP3 conversion is not available on this machine.")
    other = "en" if view == "ha" else "ha"
    b1, b2, _ = st.columns([1, 1.2, 3])
    if b1.button("🔊 Listen", key=f"listen{idx}"):
        with st.spinner("Generating audio..."):
            m["audio"][view] = speak_lang(f"{text} {stale}".strip(), view)
            m.setdefault("mp3", {}).pop(view, None)
        st.rerun()
    if b2.button(f"🌐 {'English' if other == 'en' else 'Hausa'}", key=f"switch{idx}"):
        with st.spinner("Translating..."):
            answer_in(res, other)
        m["view"] = other
        st.rerun()
    if res.get("followup"):
        st.caption("↪ Following on from your previous question")
    if res.get("understood"):
        st.caption(f"Understood as: {res['understood']}")
    meta = f"Route: {res['route']} · {res['seconds']}s"
    if res["score"] is not None and res["route"] != "count":
        meta += f" · match confidence {res['score']:.2f} (threshold {THRESH:.2f})"
    if res.get("ai_fallback"):
        meta += " · basic router (AI reading unavailable)"
    st.caption(meta)
    if res["sources"]:
        with st.expander("Sources / Majiya"):
            for name, url in res["sources"]:
                st.markdown(f"- [{name}]({url})" if url else f"- {name}")

# ---- the conversation ----
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.write("Hello! Ask me about diseases in Nigeria: symptoms, prevention, NCDC advice or weekly case numbers. "
                 "You can type or use voice.\n\nSannu! Ina iya amsa tambayoyi game da cututtuka a Najeriya. "
                 "Za ka iya rubutawa ko ka yi magana.")

for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(("🎙️ " if m.get("voice") else "") + m["text"])
            if m.get("clip"):
                st.audio(m["clip"], format=m.get("fmt", "audio/wav"))
        else:
            show_answer(m, idx)

if st.session_state.pending:
    p = st.session_state.pending
    with st.chat_message("assistant"):
        with st.spinner("Searching NCDC and WHO sources..."):
            res = answer(p["text"], p["lang"], st.session_state.ctx)
            audio_out = {}
            if st.session_state.get("autospeak"):
                audio_out[p["lang"]] = speak_lang(f'{res["answer"]} {stale_note(res, p["lang"])}'.strip(), p["lang"])
    st.session_state.messages.append({"role": "assistant", "res": res, "audio": audio_out, "lang": p["lang"]})
    if res["ctx"]["disease"] or res["ctx"].get("diseases"):
        st.session_state.ctx = res["ctx"]
    st.session_state.pending = None
    st.rerun()

typed = st.chat_input("Type your question / Rubuta tambayarka")
if typed and typed.strip():
    st.session_state.messages.append({"role": "user", "text": typed.strip()})
    st.session_state.pending = {"text": typed.strip(), "lang": lang}
    st.rerun()
