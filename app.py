"""
app.py — Jeepney Fare Check (prototype screen)

Run:   pip install streamlit
       streamlit run app.py
Needs the other project files in the same folder. First launch trains the
model if outputs/rf_model.joblib is missing (about a minute).
"""

from datetime import datetime
from pathlib import Path

import streamlit as st

from app_logic import (STOP_OPTIONS, analyze, complaint_text, load_model,
                       load_pair_distances, verdict_headline)

try:
    from zoneinfo import ZoneInfo
    NOW = lambda: datetime.now(ZoneInfo("Asia/Manila")).replace(tzinfo=None)
except Exception:                       # tzdata missing on some Windows installs
    NOW = datetime.now

st.set_page_config(page_title="Jeepney Fare Check", page_icon="🚌", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 560px; padding-top: 1.2rem;}
.proto {background: rgba(120,120,120,.15); border-radius: 8px; padding: .45rem .8rem;
        font-size: .85rem; text-align: center; margin-bottom: .8rem;}
.card {border-left: 8px solid var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
       border-radius: 10px; padding: 1rem 1.1rem; margin: .8rem 0;}
.card.ok {--c: #1a9e5c;} .card.warn {--c: #e0a100;} .card.bad {--c: #d93a3a;}
.card .head {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.card .sub {font-size: 1.05rem; margin-top: .25rem;}
.fare {font-size: 1.1rem; margin: .2rem 0 .6rem 0;}
.proof {font-size: .92rem; opacity: .85;}
.tiny {font-size: .8rem; opacity: .7;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    supplied_model = Path(__file__).resolve().parent / 'research' / 'rf_model.joblib'
    return load_model(supplied_model) if supplied_model.is_file() else load_model()


@st.cache_data
def get_dists():
    return load_pair_distances()


model, dists = get_model(), get_dists()

st.markdown('<div class="proto">Prototype · built on <b>simulated data</b></div>',
            unsafe_allow_html=True)
st.title("🚌 Jeepney Fare Check")
st.caption("Bayan to LPU-C · Is the driver's price right?")

# ---------- inputs ----------
c1, c2 = st.columns(2)
origin = c1.selectbox("Pickup", STOP_OPTIONS, index=0)
dest = c2.selectbox("Drop-off", STOP_OPTIONS, index=len(STOP_OPTIONS) - 1)
rider = st.radio("I am a", ["Student", "Regular"], horizontal=True)

if "quote" not in st.session_state:
    st.session_state["quote"] = 0.0


def set_quote(v):
    st.session_state["quote"] = float(v)


st.number_input("Driver's quote (₱)", min_value=0.0, max_value=200.0, step=0.5,
                key="quote", format="%.2f")
cols = st.columns(4)
for col, v in zip(cols, (18, 20, 22, 25)):
    col.button(f"₱{v}", on_click=set_quote, args=(v,), use_container_width=True)

with st.expander("More details (optional)"):
    claimed = st.checkbox("Driver said a “new price” applies")
    matrix = st.checkbox("A fare matrix is posted in the jeepney")
    pay = st.selectbox("When did/will you pay?", ["before", "during", "after"], index=1)

quote = st.session_state["quote"]

# ---------- result ----------
if origin == dest:
    st.warning("Pick two different stops.")
elif quote <= 0:
    st.info("Type the amount the driver asked for, or tap one of the quick buttons.")
else:
    ans = analyze(model, origin, dest, rider, quote, dists=dists, when=NOW(),
                  claimed_new_price=claimed, matrix_posted=matrix, payment_timing=pay)
    css, head, sub = verdict_headline(ans)
    icon = {"ok": "✅", "warn": "⚠️", "bad": "⛔"}[css]
    st.markdown(f'<div class="card {css}"><div class="head">{icon} {head}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
    who = "student" if ans.rider == "student" else "regular"
    st.markdown(f'<div class="fare">Correct {who} fare: <b>₱{ans.correct_fare:.2f}</b></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="proof">{ans.proof}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="tiny">Model confidence {ans.confidence:.0%}'
                f'{" · fare rule alone says: " + ans.rule_label.replace("_", " ") if ans.rule_label != ans.label else ""}'
                f'</div>', unsafe_allow_html=True)

    # ---------- complaint draft (only when overcharged) ----------
    if ans.label != "normal":
        st.divider()
        st.subheader("Report it")
        st.write("Make a draft you can review and file with LTFRB yourself.")
        plate = st.text_input("Plate number (e.g. ABC1234)", max_chars=10)
        photo = st.checkbox("I have a photo of the posted fare matrix")
        text = complaint_text(ans, plate, photo)
        st.text_area("Draft (you can edit it)", value=text, height=360,
                     key=f"draft-{plate}-{photo}-{quote}-{origin}-{dest}-{rider}")
        st.download_button("Download draft (.txt)", data=text,
                           file_name="fare_complaint_draft.txt", mime="text/plain",
                           use_container_width=True)
        st.caption("This app does not send anything. You review the draft and "
                   "file it with LTFRB yourself.")

st.divider()
st.markdown('<div class="tiny">No recording of drivers. Raw GPS points are deleted after '
            'stops are found. This app gives proof; LTFRB enforces fares. Fares follow '
            'the LTFRB formula effective Sept 28, 2026 and RA 11314.</div>',
            unsafe_allow_html=True)
