import html
import os
import random

import joblib
import pandas as pd
import streamlit as st
from textblob import TextBlob

st.set_page_config(
    page_title="Virality Estimator",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── FEATURE SCHEMA ───────────────────────────────────────────────────────
FEATURE_NAMES = [
    "hook_score", "sentiment_score", "emotional_intensity",
    "power_word_count", "title_length", "word_count",
    "number_present", "exclamation_present", "question_present",
    "caps_ratio", "video_length",
]

# ─── KEYWORD VOCABULARIES ─────────────────────────────────────────────────
HOOK_KEYWORDS = {
    "secret", "hidden", "myth", "revealed", "stop", "finally",
    "wait", "actually", "hacks", "tips", "trick", "mistake",
    "how to", "why", "surprising", "shocking", "unbelievable",
    "everyone", "nobody", "never", "always", "exposed"
}

POWER_WORDS = {
    "ultimate", "free", "proven", "instant", "magic", "easy",
    "quick", "essential", "must", "amazing", "insane", "best",
    "worst", "failed", "top", "viral", "exclusive", "blueprint",
    "shocking", "incredible", "warning", "hack", "epic",
    "mistakes", "mistake", "secret", "secrets", "never", "always",
    "dangerous", "banned", "hidden", "exposed", "unbelievable",
    "surprising", "truth", "change", "results", "win", "fail",
    "stop", "now", "real", "actual", "exactly", "only",
}

REWRITE_TEMPLATES = [
    "3 {topic} Secrets That Will Shock You",
    "Stop {topic} Immediately! (Do This Instead)",
    "How to {topic} Like a PRO in Under 60 Seconds",
    "The REAL Reason Your {topic} Is Failing",
    "Why Nobody Tells You the Truth About {topic}",
    "The Ultimate {topic} Hack You Need Right Now",
    "I Tried {topic} for 30 Days - Here's What Happened",
]

STOP_WORDS = {
    "the","a","an","is","are","was","were","my","this","that","i","you",
    "we","it","to","of","for","in","on","at","how","why","what","do",
    "not","never","always","right","wrong","actually","really","literally",
    "and","or","but","so","than","then","when","about","with","if","they",
    "shocking","hidden","secret","secrets","real","truth","ultimate","insane",
    "mistake","mistakes","tips","tricks","hacks","results","video","stuff",
}

_HOOK_EXAMPLES = [
    'Why Your {topic} Strategy Is WRONG (And How to Fix It)',
    'The Hidden Truth About {topic} Nobody Talks About',
    'Stop Making These {topic} Mistakes Right Now',
    '{n} {topic} Secrets That Will Change Everything',
    'The ONLY {topic} Guide You\'ll Ever Need',
]

_NUMBER_EXAMPLES = [
    '{n} {topic} Mistakes You\'re Making Right Now',
    '{n} {topic} Tips That Actually Work',
    '{n} Reasons Your {topic} Isn\'t Working',
]

_IMPACT_EXAMPLES = [
    'The SHOCKING Truth About {topic}',
    'Why {topic} Is Harder Than You Think',
    '{topic}: What Nobody Tells Beginners',
]

# ─── CORE FUNCTIONS ───────────────────────────────────────────────────────
def extract_features(title, video_length):
    """Extract 11 NLP and structural features from a title string."""
    title_clean = str(title).strip() if title else ""
    if not title_clean:
        title_clean = "untitled"

    title_lower = title_clean.lower()
    words = title_lower.split()
    word_count = max(len(words), 1)

    # Hook score: fraction of HOOK_KEYWORDS present, scaled to 0-10
    hook_hits = sum(1 for kw in HOOK_KEYWORDS if kw in title_lower)
    hook_score = round((hook_hits / len(HOOK_KEYWORDS)) * 10, 3)

    # Sentiment via TextBlob
    try:
        sentiment = TextBlob(title_clean).sentiment.polarity
    except:
        sentiment = 0.0
    sentiment = round(float(sentiment), 3)
    emotional_intensity = round(abs(sentiment), 3)

    # Power words
    power_word_count = sum(1 for pw in POWER_WORDS if pw in title_lower)

    # Binary flags
    has_number = 1 if any(c.isdigit() for c in title_clean) else 0
    has_exclamation = 1 if "!" in title_clean else 0
    has_question = 1 if "?" in title_clean else 0

    # Caps ratio (guard against division by zero)
    caps_count = sum(1 for c in title_clean if c.isupper())
    caps_ratio = round(caps_count / len(title_clean), 3) if title_clean else 0.0

    features_dict = {
        "hook_score":          hook_score,
        "sentiment_score":     sentiment,
        "emotional_intensity": emotional_intensity,
        "power_word_count":    float(power_word_count),
        "title_length":        float(len(title_clean)),
        "word_count":          float(word_count),
        "number_present":      float(has_number),
        "exclamation_present": float(has_exclamation),
        "question_present":    float(has_question),
        "caps_ratio":          caps_ratio,
        "video_length":        float(video_length),
    }

    feature_vector = [features_dict[name] for name in FEATURE_NAMES]
    return features_dict, feature_vector


def _extract_topic(title):
    """Extract the most meaningful word from a title for personalizing suggestions."""
    words = str(title).strip().lower().split()
    for w in words:
        clean = w.strip("!?.,;:\'\"0123456789")
        if clean and clean not in STOP_WORDS and not clean.isdigit() and len(clean) > 2:
            return clean.capitalize()
    all_words = sorted(
        [w.strip("!?.,;:\'\"") for w in words if len(w.strip("!?.,;:\'\"")) > 2],
        key=len, reverse=True
    )
    return all_words[0].capitalize() if all_words else "this"


def rewrite_title(title):
    """Generate an AI-optimized viral title using templates."""
    topic = _extract_topic(title)
    return random.choice(REWRITE_TEMPLATES).format(topic=topic)


def _fmt(template, topic, n=5):
    return template.format(topic=topic, n=n)


def get_suggestions(features, title=""):
    """Generate context-aware, specific improvement suggestions."""
    title_clean = str(title).strip()
    topic = _extract_topic(title_clean)
    n = random.choice([3, 5, 7])
    wc = int(features.get("word_count", 0))

    # Edge case: ultra-short title
    if wc <= 1 or len(title_clean) < 4:
        return [
            f"'{title_clean}' is not a hook — it's too short.",
            f"Start with a specific angle. Examples:",
            f"  \u2022 '{_fmt(random.choice(_NUMBER_EXAMPLES), topic, n)}'",
            f"  \u2022 '{_fmt(random.choice(_HOOK_EXAMPLES), topic, n)}'",
        ]

    # Edge case: bare topic word
    if wc <= 3 and features.get("hook_score", 0) < 0.4 and features.get("power_word_count", 0) == 0:
        return [
            f"'{title_clean}' is a topic, not a hook.",
            f"  \u2022 Problem angle: '{_fmt(random.choice(_HOOK_EXAMPLES), topic, n)}'",
            f"  \u2022 Number format: '{_fmt(random.choice(_NUMBER_EXAMPLES), topic, n)}'",
        ]

    suggestions = []

    if features.get("hook_score", 0) < 0.4:
        ex = _fmt(random.choice(_HOOK_EXAMPLES), topic, n)
        suggestions.append(f"Missing a hook — e.g., \"{ex}\"")

    if features.get("power_word_count", 0) == 0:
        ex = _fmt(random.choice(_IMPACT_EXAMPLES), topic, n)
        suggestions.append(f"Add power words (SHOCKING, REAL, etc.) — e.g., \"{ex}\"")

    if features.get("number_present", 0) == 0:
        ex = _fmt(random.choice(_NUMBER_EXAMPLES), topic, n)
        suggestions.append(f"A number boosts clicks — e.g., \"{ex}\"")

    vl = features.get("video_length", 0)
    if vl > 60:
        suggestions.append(f"At {int(vl)}s you may lose viewers — cut it shorter.")

    if wc > 15:
        suggestions.append(f"Title is too long ({wc} words). Trim to 8–12 words.")

    if not suggestions:
        suggestions.append(f"Strong hook! Try: \"{_fmt(random.choice(_HOOK_EXAMPLES), topic, n)}\"")

    return suggestions


@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl"):
        return None
    return joblib.load("model.pkl")


# ─── UI HELPERS ───────────────────────────────────────────────────────────
FEATURE_META = {
    "hook_score":          ("Hook score",         lambda v: f"{v:.2f} / 10", lambda v: v / 10),
    "sentiment_score":     ("Sentiment",          lambda v: f"{v:+.2f}",     lambda v: (v + 1) / 2),
    "emotional_intensity": ("Emotional intensity",lambda v: f"{v:.2f}",      lambda v: v),
    "power_word_count":    ("Power words",        lambda v: f"{int(v)}",     lambda v: min(v / 5, 1)),
    "title_length":        ("Characters",         lambda v: f"{int(v)}",     lambda v: min(v / 100, 1)),
    "word_count":          ("Words",              lambda v: f"{int(v)}",     lambda v: min(v / 20, 1)),
    "number_present":      ("Has number",         lambda v: "Yes" if v else "No", lambda v: v),
    "exclamation_present": ("Has exclamation",    lambda v: "Yes" if v else "No", lambda v: v),
    "question_present":    ("Has question",       lambda v: "Yes" if v else "No", lambda v: v),
    "caps_ratio":          ("Caps ratio",         lambda v: f"{v * 100:.0f}%", lambda v: v),
    "video_length":        ("Video length",       lambda v: f"{int(v)}s",    lambda v: v / 180),
}

SAMPLES = [
    ("Money hook", "5 Money Mistakes You're Making Right Now!"),
    ("AI hook", "The SHOCKING Truth About AI Nobody Tells You"),
    ("Weak hook", "my random video"),
]

HERO_HTML = """
<div class="hero">
    <div class="hero-badge"><span class="pulse"></span>Model ready &nbsp;·&nbsp; 11 NLP signals</div>
    <h1>Find the hook that<br><span class="grad">travels.</span></h1>
    <p>Score any short-form title before you publish. See the signals behind the number,
    then get a sharper, scroll-stopping rewrite in one click.</p>
    <div class="hero-pills">
        <span class="pill">Real-time probability</span>
        <span class="pill">Feature-level transparency</span>
        <span class="pill">Actionable rewrites</span>
    </div>
</div>
"""

BRAND_HTML = """
<div class="brand">
    <div class="brand-mark">V</div>
    <div>
        <div class="brand-name">Virality Estimator</div>
        <div class="brand-sub">Hook intelligence studio</div>
    </div>
</div>
"""

SIDEBAR_STEPS_HTML = """
<div class="side-section">
    <div class="side-heading">How scoring works</div>
    <div class="side-step"><span>01</span><p>Your hook is converted into 11 linguistic and structural signals.</p></div>
    <div class="side-step"><span>02</span><p>A trained classifier estimates the probability of viral performance.</p></div>
    <div class="side-step"><span>03</span><p>Weak signals become specific suggestions and a stronger rewrite.</p></div>
</div>
<div class="side-footer">Virality Estimator · BCA Major Project</div>
"""

EMPTY_STATE_HTML = """
<div class="empty-state">
    <div class="empty-icon">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 17l5-5 4 4 8-8"></path>
            <path d="M14 8h6v6"></path>
        </svg>
    </div>
    <div class="empty-title">Your score will appear here</div>
    <div class="empty-copy">Write a hook on the left and run the estimator. You will get a probability score, a feature-level breakdown, and a stronger title suggestion.</div>
    <div class="empty-steps">
        <span class="empty-step"><b>01</b> &nbsp;Write a hook</span>
        <span class="empty-step"><b>02</b> &nbsp;Pick a duration</span>
        <span class="empty-step"><b>03</b> &nbsp;Read the report</span>
    </div>
</div>
"""


def card_header(step, title):
    return (
        f'<div class="card-kicker"><span class="step">{step}</span>'
        f'<span>{title}</span></div>'
    )


def score_card_html(score, tier, ring, headline, detail):
    return f"""
    <div class="score-card">
        <div class="score-ring" style="--p:{score}; --ring:{ring};">
            <div class="score-ring-inner">
                <div class="score-num">{score}<small>%</small></div>
                <div class="score-sub">Virality score</div>
            </div>
        </div>
        <div class="score-meta">
            <span class="tier-chip" style="color:{ring}; border-color:{ring}44; background:{ring}12;">{tier}</span>
            <div class="score-headline">{headline}</div>
            <p class="score-copy">{detail}</p>
            <div class="meter">
                <div class="meter-fill" style="width:{score}%; background:linear-gradient(90deg,{ring}99,{ring});"></div>
            </div>
            <div class="meter-labels"><span>Low</span><span>Moderate</span><span>High</span></div>
        </div>
    </div>
    """


def feature_grid_html(features):
    cards = []
    for name in FEATURE_NAMES:
        value = float(features.get(name, 0) or 0)
        label, formatter, scale = FEATURE_META[name]
        pct = max(0.0, min(1.0, scale(value))) * 100
        cards.append(
            '<div class="feature-card">'
            f'<div class="feature-top"><span class="feature-name">{label}</span>'
            f'<span class="feature-value">{formatter(value)}</span></div>'
            f'<div class="feature-bar"><span style="width:{pct:.1f}%"></span></div>'
            '</div>'
        )
    return '<div class="feature-grid">' + ''.join(cards) + '</div>'


def suggestions_html(suggestions):
    cards = []
    for index, suggestion in enumerate(suggestions, start=1):
        text = html.escape(str(suggestion)).replace("\n", "<br>")
        cards.append(
            '<div class="suggestion-card">'
            f'<div class="suggestion-index">{index:02d}</div>'
            f'<div class="suggestion-text">{text}</div>'
            '</div>'
        )
    return '<div class="suggestion-list">' + ''.join(cards) + '</div>'


def sidebar_stats_html(meta):
    best_model = html.escape(str(meta.get("best_model", "?")))
    f1_score = html.escape(str(meta.get("f1_score", "?")))
    accuracy = html.escape(str(meta.get("accuracy", "?")))
    samples = html.escape(str(meta.get("total_samples", "?")))
    return f"""
    <div class="stat-grid">
        <div class="stat"><span class="stat-label">Best model</span><span class="stat-value">{best_model}</span></div>
        <div class="stat"><span class="stat-label">F1 score</span><span class="stat-value">{f1_score}</span></div>
        <div class="stat"><span class="stat-label">Accuracy</span><span class="stat-value">{accuracy}</span></div>
        <div class="stat"><span class="stat-label">Training rows</span><span class="stat-value">{samples}</span></div>
    </div>
    <div class="side-note">Scores are model estimates from synthetic training data, not a guarantee of platform reach.</div>
    """


def _set_sample(text):
    st.session_state["title_input"] = text


# ─── CUSTOM CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Sora:wght@400;600;700;800&display=swap');

:root {
    --bg: #07070d;
    --panel: rgba(255,255,255,0.04);
    --border: rgba(255,255,255,0.09);
    --text: #eef1f7;
    --muted: #98a2b3;
    --accent: #ff5a3c;
    --accent-2: #ff2d75;
    --cyan: #00f2fe;
}

html, body, [class*="css"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(1000px 520px at 8% -10%, rgba(255,75,43,.20), transparent 62%),
        radial-gradient(900px 500px at 92% -5%, rgba(0,242,254,.13), transparent 60%),
        radial-gradient(900px 700px at 50% 112%, rgba(255,65,108,.10), transparent 62%),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1.1rem; }
.block-container { max-width: 1440px; padding-top: 2.4rem; padding-bottom: 3.5rem; }

::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,.14); border-radius: 999px; }

.hero { padding: .5rem 0 1.4rem; animation: rise .55s ease both; }
.hero-badge { display:inline-flex; align-items:center; gap:.55rem; padding:.48rem .8rem; border-radius:999px; border:1px solid rgba(0,242,254,.18); background:rgba(0,242,254,.06); color:#8fe9ff; font-size:.72rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; }
.pulse { width:7px; height:7px; border-radius:50%; background:#22d3ee; box-shadow:0 0 0 0 rgba(34,211,238,.5); animation:pulse 2s infinite; }
.hero h1 { font-family:'Sora', sans-serif; font-size:clamp(2.5rem, 5vw, 4.5rem); line-height:1.02; letter-spacing:-.05em; margin:1rem 0 .9rem; font-weight:800; color:#f7f9fd; }
.hero h1 .grad { background:linear-gradient(95deg,#ff8a65 5%,#ff2d75 48%,#8b5cf6 100%); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { max-width:760px; color:#a5afc0; font-size:1.05rem; line-height:1.7; margin:0; }
.hero-pills { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.25rem; }
.pill { padding:.45rem .7rem; border-radius:999px; border:1px solid rgba(255,255,255,.08); background:rgba(255,255,255,.035); color:#aeb8c8; font-size:.76rem; letter-spacing:.02em; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(255,255,255,.055), rgba(255,255,255,.022));
    border: 1px solid var(--border);
    border-radius: 24px;
    box-shadow: 0 30px 90px rgba(0,0,0,.28);
    backdrop-filter: blur(18px);
    padding: .35rem .2rem;
    animation: rise .55s ease both;
}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlockBorderWrapper"] {
    box-shadow:none;
    animation:none;
}

.card-kicker { display:flex; align-items:center; gap:.6rem; color:#8e98ab; font-size:.71rem; text-transform:uppercase; letter-spacing:.18em; font-weight:600; margin:.15rem 0 .9rem; }
.card-kicker .step { color:#ff8a70; font-family:'Sora',sans-serif; letter-spacing:.05em; }
.card-kicker:after { content:""; flex:1; height:1px; background:linear-gradient(90deg, rgba(255,255,255,.12), transparent); }

.field-hint { color:#7f8a9d; font-size:.78rem; line-height:1.5; margin:-.25rem 0 .9rem; }
.mini-label, .section-label { color:#8e98ab; font-size:.7rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin:.35rem 0 .55rem; }
.microcopy { color:#6f7a8d; font-size:.74rem; text-align:center; margin-top:.65rem; letter-spacing:.02em; }

[data-testid="stWidgetLabel"] p { color:#c9d1de; font-size:.86rem; font-weight:600; letter-spacing:.01em; }
[data-baseweb="input"] { background:rgba(7,8,14,.72) !important; border:1px solid rgba(255,255,255,.12) !important; border-radius:14px !important; transition:border-color .2s, box-shadow .2s; }
[data-baseweb="input"]:focus-within { border-color:rgba(255,90,60,.65) !important; box-shadow:0 0 0 3px rgba(255,90,60,.13) !important; }
[data-baseweb="input"] input { background:transparent !important; color:#f4f6fb !important; font-size:.98rem !important; padding:.82rem .95rem !important; }
[data-baseweb="input"] input::placeholder { color:#5f6a7d !important; }

[data-testid="stSlider"] [role="slider"] { background:#ff5a3c !important; border-color:#ff5a3c !important; box-shadow:0 0 0 4px rgba(255,90,60,.14) !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background:rgba(255,255,255,.1) !important; }

.stButton > button { border-radius:13px !important; font-family:'Outfit',sans-serif !important; font-weight:600 !important; letter-spacing:.01em; transition:transform .18s ease, box-shadow .18s ease, background .18s ease !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] { background:linear-gradient(135deg,#ff5a3c,#ff2d75) !important; color:#fff !important; border:none !important; padding:.72rem 1rem !important; box-shadow:0 12px 30px rgba(255,45,117,.24) !important; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover { transform:translateY(-1px); box-shadow:0 16px 34px rgba(255,45,117,.32) !important; }
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] { background:rgba(255,255,255,.035) !important; color:#c4cddb !important; border:1px solid rgba(255,255,255,.1) !important; padding:.5rem .6rem !important; font-size:.78rem !important; font-weight:500 !important; }
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover { border-color:rgba(255,90,60,.4) !important; color:#fff !important; background:rgba(255,90,60,.08) !important; }

[data-testid="stExpander"] { border:1px solid rgba(255,255,255,.08) !important; border-radius:16px !important; background:rgba(255,255,255,.025) !important; margin-top:.9rem; overflow:hidden; }
[data-testid="stExpander"] summary { font-weight:600 !important; color:#dbe2ee !important; }
[data-testid="stExpander"] summary:hover { color:#fff !important; }

.score-card { display:flex; gap:1.6rem; align-items:center; padding:1.15rem 1.15rem 1.25rem; border-radius:20px; background:linear-gradient(135deg,rgba(255,255,255,.06),rgba(255,255,255,.018)); border:1px solid rgba(255,255,255,.09); animation:rise .5s ease both; }
.score-ring { --p:0; --ring:#22d3ee; width:168px; min-width:168px; aspect-ratio:1; border-radius:50%; background:conic-gradient(var(--ring) calc(var(--p) * 1%), rgba(255,255,255,.07) 0); display:grid; place-items:center; position:relative; }
.score-ring:after { content:""; position:absolute; inset:10px; border-radius:50%; background:#0b0c14; }
.score-ring-inner { position:relative; z-index:1; text-align:center; }
.score-num { font-family:'Sora',sans-serif; font-size:2.9rem; font-weight:800; letter-spacing:-.06em; line-height:1; color:#f8fafc; }
.score-num small { font-size:1rem; color:#8e98ab; font-weight:600; margin-left:1px; }
.score-sub { display:block; color:#7e889b; font-size:.62rem; font-weight:700; letter-spacing:.17em; text-transform:uppercase; margin-top:.45rem; }
.score-meta { flex:1; min-width:0; }
.tier-chip { display:inline-flex; align-items:center; gap:.4rem; padding:.38rem .68rem; border-radius:999px; border:1px solid; font-size:.72rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; }
.score-headline { font-family:'Sora',sans-serif; font-size:1.18rem; font-weight:700; letter-spacing:-.02em; color:#f4f7fc; margin:.75rem 0 .35rem; }
.score-copy { color:#98a2b3; font-size:.87rem; line-height:1.55; margin:0; }
.meter { position:relative; height:7px; border-radius:999px; background:rgba(255,255,255,.07); margin-top:1.05rem; }
.meter-fill { height:100%; border-radius:999px; }
.meter:after { content:""; position:absolute; left:75%; top:-4px; width:2px; height:15px; border-radius:2px; background:rgba(255,255,255,.22); }
.meter-labels { display:flex; justify-content:space-between; color:#6f7a8d; font-size:.6rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin-top:.4rem; }

.feature-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.55rem; padding:.1rem 0 .25rem; }
.feature-card { background:rgba(255,255,255,.028); border:1px solid rgba(255,255,255,.065); border-radius:13px; padding:.72rem .8rem; }
.feature-top { display:flex; align-items:baseline; justify-content:space-between; gap:.5rem; }
.feature-name { color:#a6b0c0; font-size:.74rem; }
.feature-value { color:#f0f3f8; font-family:'Sora',sans-serif; font-size:.84rem; font-weight:600; white-space:nowrap; }
.feature-bar { height:4px; border-radius:999px; background:rgba(255,255,255,.07); margin-top:.5rem; overflow:hidden; }
.feature-bar > span { display:block; height:100%; border-radius:999px; background:linear-gradient(90deg,#ff7a59,#ff2d75); }

.suggestion-list { display:flex; flex-direction:column; gap:.5rem; margin-bottom:.35rem; }
.suggestion-card { display:flex; gap:.7rem; padding:.72rem .8rem; border-radius:13px; background:rgba(255,255,255,.028); border:1px solid rgba(255,255,255,.065); border-left:3px solid #ff5a3c; }
.suggestion-index { flex:none; width:23px; height:23px; border-radius:50%; display:grid; place-items:center; background:rgba(255,90,60,.12); color:#ff9a82; font-family:'Sora',sans-serif; font-size:.66rem; font-weight:700; }
.suggestion-text { color:#c6cfdd; font-size:.86rem; line-height:1.52; }

.optimized { position:relative; overflow:hidden; padding:1rem 1.1rem; border-radius:15px; border:1px solid rgba(0,242,254,.22); background:linear-gradient(135deg,rgba(0,242,254,.09),rgba(79,172,254,.035)); margin-bottom:.25rem; }
.optimized:before { content:""; position:absolute; width:160px; height:160px; right:-60px; top:-80px; border-radius:50%; background:radial-gradient(circle,rgba(0,242,254,.18),transparent 68%); }
.optimized-label { position:relative; color:#7fe7ff; font-size:.64rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
.optimized-title { position:relative; color:#f4f8ff; font-family:'Sora',sans-serif; font-size:1.05rem; font-weight:600; line-height:1.5; margin-top:.4rem; }

.empty-state { min-height:330px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:1.4rem .8rem; }
.empty-icon { width:62px; height:62px; border-radius:19px; display:grid; place-items:center; border:1px solid rgba(255,255,255,.09); background:rgba(255,255,255,.035); color:#8b95a8; margin-bottom:1rem; }
.empty-title { font-family:'Sora',sans-serif; font-size:1.04rem; font-weight:600; color:#dfe5ef; margin-bottom:.35rem; }
.empty-copy { max-width:330px; color:#8f99ab; font-size:.88rem; line-height:1.6; }
.empty-steps { display:flex; flex-wrap:wrap; justify-content:center; gap:.45rem; margin-top:1.2rem; }
.empty-step { padding:.42rem .65rem; border-radius:999px; border:1px solid rgba(255,255,255,.08); background:rgba(255,255,255,.025); color:#7f8a9d; font-size:.7rem; }
.empty-step b { color:#c8d0dd; font-weight:600; }

[data-testid="stSidebar"] { background:linear-gradient(180deg,rgba(13,14,23,.99),rgba(7,8,13,.99)); border-right:1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
.brand { display:flex; align-items:center; gap:.7rem; margin-bottom:1.1rem; }
.brand-mark { width:38px; height:38px; border-radius:12px; display:grid; place-items:center; background:linear-gradient(135deg,#ff5a3c,#ff2d75); color:#fff; font-family:'Sora',sans-serif; font-weight:800; font-size:1rem; box-shadow:0 10px 24px rgba(255,45,117,.24); }
.brand-name { color:#f2f5fa; font-family:'Sora',sans-serif; font-weight:700; font-size:.95rem; letter-spacing:-.02em; }
.brand-sub { color:#778295; font-size:.64rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase; margin-top:.1rem; }
.side-section { margin-top:1.1rem; }
.side-heading { color:#8792a5; font-size:.66rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.55rem; }
.stat-grid { display:grid; grid-template-columns:1fr 1fr; gap:.45rem; margin:.65rem 0 .8rem; }
.stat { padding:.62rem .65rem; border-radius:12px; background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.065); }
.stat-label { display:block; color:#768195; font-size:.6rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; }
.stat-value { display:block; color:#edf1f7; font-family:'Sora',sans-serif; font-size:.82rem; font-weight:600; margin-top:.22rem; }
.side-note { color:#768195; font-size:.73rem; line-height:1.55; }
.side-step { display:flex; gap:.55rem; margin-bottom:.55rem; }
.side-step span { flex:none; width:20px; height:20px; border-radius:50%; display:grid; place-items:center; background:rgba(255,90,60,.1); color:#ff9a82; font-size:.6rem; font-weight:700; }
.side-step p { margin:0; color:#96a1b2; font-size:.77rem; line-height:1.5; }
.side-footer { color:#5f6a7d; font-size:.66rem; letter-spacing:.06em; margin-top:1.8rem; padding-top:.8rem; border-top:1px solid rgba(255,255,255,.06); }

@keyframes rise { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
@keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(34,211,238,.45); } 70% { box-shadow:0 0 0 7px rgba(34,211,238,0); } 100% { box-shadow:0 0 0 0 rgba(34,211,238,0); } }

@media (max-width: 900px) {
    .score-card { flex-direction:column; text-align:center; }
    .feature-grid { grid-template-columns:1fr; }
}
</style>
""", unsafe_allow_html=True)

# ─── MODEL LOADING ────────────────────────────────────────────────────────
model_data = load_model()

if "title_input" not in st.session_state:
    st.session_state.title_input = ""

# ─── HERO ─────────────────────────────────────────────────────────────────
st.markdown(HERO_HTML, unsafe_allow_html=True)

col1, col2 = st.columns([1.02, 1], gap="large")

# ─── INPUT PANEL ──────────────────────────────────────────────────────────
with col1:
    with st.container(border=True):
        st.markdown(card_header("01", "Describe your hook"), unsafe_allow_html=True)
        title_input = st.text_input(
            "Hook / title",
            key="title_input",
            placeholder="e.g., 5 Money Mistakes You're Making Right Now!",
        )
        st.markdown(
            '<div class="field-hint">Short, specific, and emotionally charged titles tend to score higher.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mini-label">Try a sample</div>', unsafe_allow_html=True)
        sample_cols = st.columns(len(SAMPLES))
        for column, (label, sample_title) in zip(sample_cols, SAMPLES):
            with column:
                st.button(
                    label,
                    key=f"sample_{label}",
                    on_click=_set_sample,
                    args=(sample_title,),
                    use_container_width=True,
                )

        video_length = st.slider(
            "Video length (seconds)",
            min_value=1,
            max_value=180,
            value=15,
            step=1,
            help="Shorter videos often retain more viewers.",
        )
        analyze_btn = st.button(
            "Estimate virality",
            key="analyze",
            type="primary",
            use_container_width=True,
        )
        st.markdown(
            '<div class="microcopy">Private by design · runs locally in your session</div>',
            unsafe_allow_html=True,
        )

# ─── RESULTS PANEL ────────────────────────────────────────────────────────
with col2:
    with st.container(border=True):
        st.markdown(card_header("02", "Your virality report"), unsafe_allow_html=True)

        if analyze_btn:
            if not title_input.strip():
                st.error("Please enter a title/hook to analyze.")
            elif model_data is None:
                st.error("Model not found. Run notebook.ipynb first.")
            else:
                features_dict, _ = extract_features(title_input, video_length)

                pipeline = model_data["model"]
                input_df = pd.DataFrame([features_dict])[FEATURE_NAMES]
                prob = pipeline.predict_proba(input_df)[0][1]
                score = int(prob * 100)

                if score >= 75:
                    tier = "High potential"
                    ring = "#22d3ee"
                    headline = "Strong viral signals."
                    detail = "This hook carries the kinds of signals that tend to earn clicks and retention."
                elif score >= 50:
                    tier = "Moderate potential"
                    ring = "#ffd60a"
                    headline = "A promising base."
                    detail = "The hook has some traction, but a few sharper signals could lift it further."
                else:
                    tier = "Low potential"
                    ring = "#94a3b8"
                    headline = "Needs a stronger angle."
                    detail = "The model sees few viral cues. Use the suggestions below to rebuild the hook."

                st.markdown(
                    score_card_html(score, tier, ring, headline, detail),
                    unsafe_allow_html=True,
                )

                with st.expander("Feature breakdown", expanded=False):
                    st.markdown(feature_grid_html(features_dict), unsafe_allow_html=True)

                st.markdown(
                    '<div class="section-label">Improvement plan</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    suggestions_html(get_suggestions(features_dict, title_input)),
                    unsafe_allow_html=True,
                )

                improved = rewrite_title(title_input)
                st.markdown(
                    '<div class="section-label">Suggested rewrite</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="optimized">'
                    '<div class="optimized-label">Try this version</div>'
                    f'<div class="optimized-title">{html.escape(improved)}</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(EMPTY_STATE_HTML, unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    if model_data:
        st.success("Model loaded")
        st.markdown(
            sidebar_stats_html(model_data.get("info", {})),
            unsafe_allow_html=True,
        )
    else:
        st.warning("No model found. Run notebook.ipynb first.")
    st.markdown(SIDEBAR_STEPS_HTML, unsafe_allow_html=True)
