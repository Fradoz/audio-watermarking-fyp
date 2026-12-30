import os
import io
import json
import math
import tempfile
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torchaudio

from model_v3 import load_system, load_key, AttackLayer, Config
from protect import ProtectedSystem

# ── Colours: one palette for the whole dashboard (theme in .streamlit/config.toml) ──
NAVY, BLUE = "#1A2744", "#1A5276"
GREEN, AMBER, RED, GREY = "#1E8449", "#D68910", "#C0392B", "#7F8C8D"
PURPLE, TEAL, LIGHT_BLUE, BAND = "#7D3C98", "#0E6655", "#85C1E9", "#F5B041"
CHART_BG = "#F8F9FA"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML-Based Audio Watermarking Dashboard",
    page_icon=(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
               if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")) else "🎵"),
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
def _logo_data_uri(px=160):
    """Small data-URI copy of logo.png for the loading card (empty string if the file is missing)."""
    import base64
    try:
        from PIL import Image as _PILImage
        im = _PILImage.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")).convert("RGBA")
        im.thumbnail((px, px))
        buf = io.BytesIO(); im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


_LOGO_URI = _logo_data_uri()
_SPIN_LOGO = (f'background: url("{_LOGO_URI}") center / 58% no-repeat;' if _LOGO_URI else "")
_SPIN_EMOJI = '""' if _LOGO_URI else '"🎵"'

st.markdown(f"""
<style>
  /* page */
  [data-testid="stAppViewContainer"] {{ background: linear-gradient(180deg, #F4F7FC 0%, #FFFFFF 340px); }}
  [data-testid="stHeader"] {{ background: transparent; }}
  .st-key-theme_switch {{
    position: fixed; top: 9px; right: 150px; z-index: 1000003; width: auto !important;
    background: #FFFFFF; border: 1.5px solid #CFE0F7; border-radius: 999px;
    padding: 5px 18px 5px 14px; box-shadow: 0 4px 14px rgba(30,95,208,.18); zoom: 1.2;
  }}
  .st-key-theme_switch label p {{ font-size: 15px; font-weight: 800; color: {NAVY}; margin: 0; white-space: nowrap; }}
  .st-key-theme_switch:hover {{ box-shadow: 0 6px 18px rgba(30,95,208,.30); }}
  .st-key-protect_switch {{
    background: rgba(255,255,255,.07); border: 1.5px solid rgba(160,200,255,.28); border-radius: 999px;
    padding: 8px 14px 8px 14px; margin: 4px 0 2px; box-shadow: 0 4px 14px rgba(0,0,0,.25);
    transition: box-shadow .25s ease, border-color .25s ease, background .25s ease;
  }}
  .st-key-protect_switch label p {{ font-size: 16px; font-weight: 800; color: #FFFFFF !important; margin: 0; white-space: nowrap; }}
  .st-key-protect_switch:hover {{ border-color: rgba(140,200,255,.6); }}
  .st-key-protect_switch:has(input:checked) {{
    background: linear-gradient(90deg, rgba(34,211,238,.20), rgba(30,95,208,.30));
    border-color: #22D3EE; box-shadow: 0 0 0 3px rgba(34,211,238,.18), 0 6px 18px rgba(34,211,238,.28);
  }}
  [data-testid="stMainBlockContainer"] {{ padding-top: 2.2rem; }}
  h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
  h2, h3 {{ font-weight: 700; }}

  /* sidebar */
  [data-testid="stSidebar"] {{ background: linear-gradient(175deg, #0F1B38 0%, {NAVY} 45%, #1F3A6B 100%); }}
  [data-testid="stSidebar"] * {{ color: #E8EEF7 !important; }}
  /* big card-style navigation buttons with a large icon */
  [data-testid="stSidebar"] [role="radiogroup"] {{ gap: 10px; }}
  [data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: 16px 16px; border-radius: 14px; margin-bottom: 0; width: 100%;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16);
    box-shadow: 0 3px 10px rgba(0,0,0,.18); transition: transform .12s, background .15s, box-shadow .15s;
    cursor: pointer;
  }}
  /* hide the small round radio dot */
  [data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child {{ display: none; }}
  [data-testid="stSidebar"] [role="radiogroup"] {{ width: 100%; align-items: stretch !important; }}
  [data-testid="stSidebar"] [data-testid="stRadioOption"] {{ width: 100% !important; align-self: stretch; }}
  [data-testid="stSidebar"] [role="radiogroup"] label {{ display: flex; box-sizing: border-box; }}
  [data-testid="stSidebar"] [role="radiogroup"] label > div {{ width: 100%; }}
  [data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 17px; font-weight: 700; line-height: 1.2; margin: 0; }}
  [data-testid="stSidebar"] [role="radiogroup"] label p::first-letter {{ font-size: 32px; line-height: 1; }}
  [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
    background: rgba(255,255,255,.14); transform: translateY(-2px); box-shadow: 0 7px 16px rgba(0,0,0,.28);
  }}
  [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(135deg, #2E86C1, #5DADE2);
    border-color: #AED6F1; box-shadow: 0 0 0 2px rgba(174,214,241,.45), 0 8px 18px rgba(46,134,193,.45);
  }}
  /* big card-style choice buttons in the main area (replaces the small round radio dots) */
  [data-testid="stMain"] [role="radiogroup"] {{ gap: 12px; }}
  [data-testid="stMain"] [data-testid="stRadioOption"] {{
    padding: 16px 20px; border-radius: 14px; background: white; border: 2px solid #D6E2F3;
    box-shadow: 0 3px 10px rgba(26,39,68,.07); cursor: pointer; min-width: 230px; box-sizing: border-box;
    transition: transform .12s, box-shadow .15s, border-color .15s;
  }}
  [data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
  [data-testid="stMain"] [data-testid="stRadioOption"] p {{ font-size: 17px; font-weight: 700; line-height: 1.25; margin: 0; color: {NAVY}; }}
  [data-testid="stMain"] [data-testid="stRadioOption"] p::first-letter {{ font-size: 30px; line-height: 1; }}
  [data-testid="stMain"] [data-testid="stRadioOption"]:hover {{
    transform: translateY(-2px); border-color: #5DADE2; box-shadow: 0 8px 18px rgba(26,39,68,.14);
  }}
  [data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) {{
    background: linear-gradient(135deg, {BLUE}, #2E86C1); border-color: #AED6F1;
    box-shadow: 0 0 0 3px rgba(93,173,226,.35), 0 8px 18px rgba(46,134,193,.35);
  }}
  [data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) p {{ color: white !important; }}
  /* loading card with an animated logo while the model is working */
  @keyframes as-spin {{ to {{ transform: rotate(360deg); }} }}
  @keyframes as-pulse {{ 0%,100% {{ transform: scale(.88); }} 50% {{ transform: scale(1.12); }} }}
  @keyframes as-glow {{ 0%,100% {{ box-shadow: 0 8px 24px rgba(26,39,68,.14); }} 50% {{ box-shadow: 0 8px 34px rgba(46,134,193,.45); }} }}
  [data-testid="stSpinner"] {{
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 18px;
    padding: 34px 20px; margin: 14px 0; border-radius: 18px; border: 2px solid #AED6F1;
    background: linear-gradient(135deg, #F4F8FE, #E3EEFB); animation: as-glow 1.8s ease-in-out infinite;
  }}
  [data-testid="stSpinner"] > i, [data-testid="stSpinner"] svg, [data-testid="stSpinner"] [role="progressbar"],
  [data-testid="stSpinnerIcon"], [data-testid="stSpinner"] > div > span {{ display: none !important; }}
  [data-testid="stSpinner"] > div {{ display: flex; justify-content: center; width: 100%; }}
  [data-testid="stSpinner"] {{ position: relative; }}
  [data-testid="stSpinner"]::before {{
    content: {_SPIN_EMOJI}; display: flex; align-items: center; justify-content: center; font-size: 36px;
    width: 96px; height: 96px; box-sizing: border-box; {_SPIN_LOGO}
    animation: as-pulse 1.8s ease-in-out infinite;
  }}
  [data-testid="stSpinner"]::after {{
    content: ""; position: absolute; top: 34px; left: 50%; margin-left: -48px; width: 96px; height: 96px;
    border-radius: 50%; box-sizing: border-box; border: 6px solid #D6E2F3;
    border-top-color: #2E86C1; border-right-color: #5DADE2; animation: as-spin 1.1s linear infinite;
  }}
  [data-testid="stSpinner"] p, [data-testid="stSpinner"] > div {{ font-size: 18px; font-weight: 700; color: {NAVY}; animation: as-pulse 1.8s ease-in-out infinite; }}
  .brand-title {{ margin: 4px 0; font-size: 18px; color: #A9DFBF !important; }}
  .brand-sub {{ margin: 0; font-size: 12px; color: #AED6F1 !important; }}
  .mode-badge {{ display: inline-block; padding: 3px 10px; border-radius: 10px; font-size: 12px;
                 background: #2E4A7D; margin-top: 6px; }}

  /* hero banner on every page */
  .hero {{
    background: radial-gradient(circle at 92% 20%, rgba(93,173,226,.45), transparent 42%),
                linear-gradient(120deg, {NAVY} 0%, {BLUE} 60%, #2E86C1 100%);
    border-radius: 18px; padding: 26px 32px; margin: 0 0 22px; color: white;
    box-shadow: 0 8px 24px rgba(26,39,68,.18); position: relative; overflow: hidden;
  }}
  .hero .bars {{ position: absolute; right: 26px; bottom: 14px; display: flex; gap: 5px; align-items: flex-end; opacity: .55; }}
  .hero .bars i {{ width: 6px; border-radius: 3px; background: #AED6F1; display: block; }}
  .hero .hero-logo {{ vertical-align: middle; margin: -6px 14px 0 0; filter: drop-shadow(0 2px 6px rgba(0,0,0,.35)); }}
  .hero h1 {{ color: white !important; margin: 0; font-size: 30px; font-weight: 800; }}
  .hero p {{ color: #D6EAF8; margin: 6px 0 0; font-size: 15px; max-width: 70%; }}

  /* metric cards */
  [data-testid="stMetric"] {{
    background: white; border: 1px solid #E3E9F3; border-radius: 14px; padding: 14px 18px;
    box-shadow: 0 2px 10px rgba(26,39,68,.06);
  }}
  [data-testid="stMetricLabel"] {{ color: #5D6D7E; font-weight: 600; }}
  [data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 800; }}

  /* buttons */
  .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
    background: linear-gradient(90deg, {BLUE}, #2E86C1); border: 0; border-radius: 12px;
    font-weight: 700; font-size: 18px; padding: .95rem 1.4rem; min-height: 3.4rem;
    box-shadow: 0 4px 14px rgba(26,82,118,.28);
    transition: transform .12s, box-shadow .12s;
  }}
  .stButton > button[kind="primary"]:hover {{ transform: translateY(-1px); box-shadow: 0 7px 18px rgba(26,82,118,.35); }}
  .stButton > button, .stDownloadButton > button {{ border-radius: 12px; font-weight: 600; }}

  /* upload box, tabs, inputs, tables */
  [data-testid="stFileUploaderDropzone"] {{ border: 2px dashed #9DB7D9; border-radius: 14px; background: #F4F8FE; }}
  /* tabs as big card buttons */
  [data-testid="stTabs"] [role="tablist"] {{ gap: 12px; border-bottom: 0; padding: 4px 0 14px; }}
  [data-testid="stTabs"] [role="tab"] {{
    flex: 1; min-width: 220px; height: auto; padding: 16px 20px; border-radius: 14px; background: white;
    border: 2px solid #D6E2F3; box-shadow: 0 3px 10px rgba(26,39,68,.07); transition: transform .12s, box-shadow .15s;
  }}
  [data-testid="stTabs"] [role="tab"] p {{ font-size: 18px; font-weight: 700; color: {NAVY}; margin: 0; }}
  [data-testid="stTabs"] [role="tab"] p::first-letter {{ font-size: 30px; }}
  [data-testid="stTabs"] [role="tab"]:hover {{ transform: translateY(-2px); box-shadow: 0 8px 18px rgba(26,39,68,.14); }}
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    background: linear-gradient(135deg, {BLUE}, #2E86C1); border-color: #AED6F1;
    box-shadow: 0 0 0 3px rgba(93,173,226,.35), 0 8px 18px rgba(46,134,193,.35);
  }}
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: white; }}
  [data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}
  [data-baseweb="input"], [data-baseweb="select"] > div {{ border-radius: 10px; }}
  [data-testid="stImage"] img, [data-testid="stPyplot"] img {{ border-radius: 12px; }}
  [data-testid="stPyplot"] {{ background: white; border: 1px solid #E3E9F3; border-radius: 14px; padding: 8px;
                               box-shadow: 0 2px 10px rgba(26,39,68,.05); }}
  [data-testid="stTable"] table {{ border-radius: 12px; overflow: hidden; }}
  [data-testid="stTable"] th {{ background: #EAF1FB; color: {NAVY}; }}
  [data-testid="stExpander"] {{ border-radius: 12px; border: 1px solid #E3E9F3; background: white; }}
  .stAlert {{ border-radius: 12px; }}
  hr {{ border-color: #E3E9F3; }}

  /* verdicts */
  .metric-card {{ background: #F0F4FF; border-radius: 12px; padding: 16px 20px;
                  border-left: 4px solid {BLUE}; margin-bottom: 8px; }}
  .verdict {{ border-radius: 14px; padding: 18px 22px; margin: 8px 0 14px; border: 2px solid;
              box-shadow: 0 4px 14px rgba(26,39,68,.07); }}
  .verdict h3 {{ margin: 0 0 4px; font-size: 22px; }}
  .verdict p {{ margin: 0; font-size: 15px; }}
  .verdict-ok   {{ background: #EAF6EE; border-color: {GREEN}; }}
  .verdict-ok h3 {{ color: {GREEN}; }}
  .verdict-warn {{ background: #FDF3E1; border-color: {AMBER}; }}
  .verdict-warn h3 {{ color: #9A6207; }}
  .verdict-bad  {{ background: #FBECEA; border-color: {RED}; }}
  .verdict-bad h3 {{ color: {RED}; }}
  .verdict-none {{ background: #F2F4F4; border-color: {GREY}; }}
  .verdict-none h3 {{ color: #515A5A; }}
</style>
""", unsafe_allow_html=True)


# ── Soft dark theme (switched on from the toggle at the top of the sidebar) ────
# Not pure black: a deep blue-grey page, slightly lighter cards, light blue accents.
DARK_CSS = """
<style>
  [data-testid="stApp"] { color-scheme: dark; }
  [data-testid="stApp"], [data-testid="stAppViewContainer"] { background: #1F2535 !important; }
  [data-testid="stHeader"] { background: transparent !important; }
  .st-key-theme_switch { background: #283048 !important; border-color: #3B4562 !important; box-shadow: 0 4px 14px rgba(0,0,0,.35) !important; }
  .st-key-theme_switch label p { color: #E8ECF5 !important; }
  [data-testid="stHeader"] *, [data-testid="stToolbar"] * { color: #C9D2E6 !important; }
  [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
  [data-testid="stMain"] h4, [data-testid="stMain"] h5 { color: #EEF2FA !important; }
  [data-testid="stMain"] .stMarkdown p, [data-testid="stMain"] .stMarkdown li,
  [data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] label p,
  [data-testid="stMain"] [data-testid="stMarkdownContainer"] { color: #E3E8F3; }
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, [data-testid="stMain"] small { color: #A9B3C9 !important; }
  [data-testid="stMain"] a { color: #7EC3F0; }
  .hero h1 { color: white !important; }
  .hero p { color: #D6EAF8 !important; }
  hr, [data-testid="stDivider"] { border-color: #3B4562 !important; }

  /* cards */
  [data-testid="stMetric"] { background: #283048; border-color: #3B4562; box-shadow: 0 2px 12px rgba(0,0,0,.25); }
  [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] { color: #A9B3C9 !important; }
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] div { color: #F1F4FB !important; }
  [data-testid="stMain"] [data-testid="stRadioOption"] { background: #283048; border-color: #3B4562; box-shadow: 0 3px 12px rgba(0,0,0,.25); }
  [data-testid="stMain"] [data-testid="stRadioOption"] p { color: #E8ECF5 !important; }
  [data-testid="stMain"] [data-testid="stRadioOption"]:hover { border-color: #5DADE2; }
  [data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) p { color: white !important; }
  [data-testid="stTabs"] [role="tab"] { background: #283048; border-color: #3B4562; box-shadow: 0 3px 12px rgba(0,0,0,.25); }
  [data-testid="stTabs"] [role="tab"] p { color: #E8ECF5; }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: white; }
  [data-testid="stExpander"] { background: #283048; border-color: #3B4562; }
  [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: #E8ECF5 !important; }
  .metric-card { background: #283048; color: #E3E8F3; }
  .metric-card b { color: #F1F4FB; }
  [data-testid="stPyplot"] { background: #E9EEF7; border-color: #3B4562; }
  [data-testid="stSpinner"] { background: linear-gradient(135deg, #283048, #2F3A58); border-color: #4A5E8A; }
  [data-testid="stSpinner"] p, [data-testid="stSpinner"] > div { color: #E8ECF5; }
  [data-testid="stSpinner"]::after { border-color: #3B4562; border-top-color: #5DADE2; border-right-color: #85C1E9; }

  /* verdict cards */
  .verdict { box-shadow: 0 4px 16px rgba(0,0,0,.28); color: #E3E8F3; }
  .verdict p { color: #D5DCEB !important; }
  .verdict-ok { background: rgba(46,160,90,.16); border-color: #45B36B; }
  .verdict-ok h3 { color: #7FE0A0 !important; }
  .verdict-warn { background: rgba(232,160,40,.16); border-color: #E0A030; }
  .verdict-warn h3 { color: #F2C46D !important; }
  .verdict-bad { background: rgba(225,85,70,.16); border-color: #E06A5C; }
  .verdict-bad h3 { color: #FF9C90 !important; }
  .verdict-none { background: #283048; border-color: #4A5778; }
  .verdict-none h3 { color: #DDE3F0 !important; }

  /* info / success / warning / error boxes */
  [data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius: 12px; }
  [data-testid="stAlert"] p, [data-testid="stAlertContainer"] p { color: #E8ECF5 !important; }
  [data-testid="stAlert"] [data-baseweb="notification"] { background-color: rgba(93,173,226,.14) !important; }

  /* inputs, uploader, selects */
  [data-testid="stFileUploaderDropzone"] { background: #262E44; border-color: #55678F; }
  [data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderDropzone"] small { color: #C9D2E6 !important; }
  [data-testid="stFileUploaderDropzone"] button { background: #333E5C; border-color: #55678F; }
  [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileName"] { color: #E8ECF5 !important; }
  [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
    background: #2B3452 !important; border-color: #4A5778 !important; }
  [data-baseweb="input"] input, [data-baseweb="base-input"] input, [data-baseweb="select"] div, textarea { color: #EEF2FA !important; -webkit-text-fill-color: #EEF2FA; }
  [data-testid="stNumberInput"] button { background: #333E5C; color: #E8ECF5; border-color: #4A5778; }
  [data-baseweb="popover"] *, [data-baseweb="menu"], ul[role="listbox"] { background-color: #2B3452; color: #EEF2FA; }
  input, [data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] > div,
  [data-baseweb="input"] > div, [data-baseweb="base-input"], [data-baseweb="select"] > div > div {
    background-color: #2B3452 !important; color: #EEF2FA !important; }
  [data-testid="stMultiSelect"] div:not([data-testid="stWidgetLabel"]):not([data-testid="stWidgetLabel"] *), [data-testid="stSelectbox"] div:not([data-testid="stWidgetLabel"]):not([data-testid="stWidgetLabel"] *) { background-color: #2B3452 !important; color: #EEF2FA !important; }
  input::placeholder { color: #8F9BB5 !important; -webkit-text-fill-color: #8F9BB5; }
  [data-testid="stFileUploaderFile"], [data-testid="stFileChip"], [data-testid="stFileUploaderFile"] > div {
    background-color: #333E5C !important; border-radius: 10px; }
  [data-testid="stFileUploaderFile"] *, [data-testid="stFileChip"] * { color: #E8ECF5 !important; }
  [data-testid="stFileUploaderFile"] small, [data-testid="stFileChip"] small { color: #A9B3C9 !important; }
  [data-baseweb="tag"] { background-color: #3F6A93 !important; }
  [data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stTickBarMin"],
  [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #E3E8F3 !important; }
  .stButton > button:not([kind="primary"]), .stDownloadButton > button:not([kind="primary"]) {
    background: #2B3452; color: #EEF2FA; border-color: #4A5778; }
  [data-testid="stCheckbox"] p, [data-testid="stToggle"] p { color: #E3E8F3 !important; }
  code { background: #2B3452 !important; color: #BFE3FA !important; }
  [data-testid="stCode"] pre, [data-testid="stCode"] { background: #262E44 !important; }

  /* tables are drawn on a canvas, so flip them to dark with a filter */
  [data-testid="stDataFrame"] { filter: invert(.86) hue-rotate(180deg); border-radius: 12px; }
  [data-testid="stTable"] table { color: #E3E8F3; } [data-testid="stTable"] th { background: #2F3A58; color: #EEF2FA; }
  [data-testid="stTable"] td { border-color: #3B4562; }
  [data-testid="stImage"] img { filter: brightness(.95); }
</style>
"""
if st.session_state.get("dark_mode", False):
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def page_hero(icon, title, subtitle=""):
    """Banner at the top of each page (looks only; no logic)."""
    heights = [10, 22, 14, 30, 18, 26, 12, 20, 32, 16, 24, 10]
    bars = "".join(f'<i style="height:{h}px"></i>' for h in heights)
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="hero"><h1>{icon} {title}</h1>{sub}<div class="bars">{bars}</div></div>',
                unsafe_allow_html=True)


# ── Cached model loader ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def get_system():
    return load_system()


@st.cache_resource(show_spinner="Preparing protected mode...")
def get_protected():
    """Protected mode (protect.py): same model and key, Owner ID scrambled differently in every second."""
    return ProtectedSystem(get_system()[0], load_key())


# ── Helpers ────────────────────────────────────────────────────────────────────
# WAV/FLAC/OGG are read directly; MP3/M4A/AAC are decoded with the bundled FFmpeg
AUDIO_TYPES = ["wav", "mp3", "m4a", "aac", "flac", "ogg", "aiff", "aif", "opus", "wma"]

# Export formats offered on the Embed page: key -> (label, file extension, mime type)
EXPORT_FORMATS = {
    "wav":  ("🎼 WAV (best quality, recommended)", "wav",  "audio/wav"),
    "flac": ("🗜️ FLAC (lossless, smaller)",        "flac", "audio/flac"),
    "mp3":  ("🎧 MP3 (small, lossy)",              "mp3",  "audio/mpeg"),
    "m4a":  ("📱 M4A / AAC (small, lossy)",        "m4a",  "audio/mp4"),
    "ogg":  ("🌀 OGG (small, lossy)",              "ogg",  "audio/ogg"),
}


def encode_audio(tensor: torch.Tensor, sr: int, fmt: str) -> bytes:
    """Encode the watermarked audio in the chosen export format. WAV/FLAC/OGG use soundfile,
    MP3 and M4A use the bundled FFmpeg (192 kbps)."""
    import soundfile as sf
    if fmt == "wav":
        return wav_bytes(tensor, sr)
    data = tensor.squeeze(0).numpy()
    if fmt in ("flac", "ogg"):
        buf = io.BytesIO()
        sf.write(buf, data, sr, format=fmt.upper(), subtype="PCM_16" if fmt == "flac" else "VORBIS")
        return buf.getvalue()
    from model_v3 import find_ffmpeg
    import subprocess
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("FFmpeg was not found, so MP3 and M4A export is not available. Choose WAV, FLAC or OGG.")
    codec = {"mp3": ["-c:a", "libmp3lame", "-b:a", "192k"], "m4a": ["-c:a", "aac", "-b:a", "192k"]}[fmt]
    src = dst = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
            t.write(wav_bytes(tensor, sr)); src = t.name
        dst = src[:-4] + "." + fmt
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, *codec, dst], capture_output=True)
        if r.returncode != 0 or not os.path.exists(dst):
            raise RuntimeError("Could not encode the file: " + r.stderr.decode(errors="ignore")[-200:])
        with open(dst, "rb") as f:
            return f.read()
    finally:
        for p in (src, dst):
            if p and os.path.exists(p):
                os.unlink(p)


def upload_suffix(uploaded) -> str:
    """Keep the uploaded file's extension on the temp copy so the right decoder is used."""
    ext = os.path.splitext(uploaded.name)[1].lower()
    return ext if ext.lstrip(".") in AUDIO_TYPES else ".wav"


def show_sync_note(result: dict):
    """Tell the user when the file was trimmed or its speed changed and the detector corrected it."""
    if result.get("speed"):
        st.info(f"⏩ This file was sped up or slowed down (it plays at {result['speed'] * 100:.2f}% of the "
                f"original speed). The detector found the change and undid it before reading the watermark.")
    if result.get("offset"):
        st.info(f"✂️ The file does not start on a watermark segment boundary (it was probably trimmed). "
                f"The detector re-synchronised {result['offset'] / cfg.SAMPLE_RATE * 1000:.1f} ms into the file "
                f"(sync peak {result['sync_peak_z']:.0f}σ above chance).")

def wav_bytes(tensor: torch.Tensor, sr: int) -> bytes:
    import soundfile as sf
    import io as _io
    buf = _io.BytesIO()
    data = tensor.squeeze(0).numpy()
    sf.write(buf, data, sr, format='WAV', subtype='PCM_16')
    buf.seek(0)
    return buf.read()


def waveform_fig(original: torch.Tensor, watermarked: torch.Tensor = None, sr: int = 16000):
    fig, axes = plt.subplots(1 if watermarked is None else 2, 1, figsize=(10, 3 if watermarked is None else 5))
    if watermarked is None:
        axes = [axes]
    t = np.arange(original.shape[-1]) / sr
    axes[0].plot(t, original.squeeze().numpy(), color=BLUE, lw=0.6)
    axes[0].set_title("Original Audio", fontsize=10)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude")
    axes[0].set_facecolor(CHART_BG)
    if watermarked is not None:
        axes[1].plot(t, watermarked.squeeze().numpy(), color=GREEN, lw=0.6)
        axes[1].set_title("Watermarked Audio", fontsize=10)
        axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Amplitude")
        axes[1].set_facecolor(CHART_BG)
    plt.tight_layout()
    return fig


def snr_db(original: torch.Tensor, watermarked: torch.Tensor) -> float:
    noise = watermarked - original
    s_pow = original.pow(2).mean() + 1e-8
    n_pow = noise.pow(2).mean()    + 1e-8
    return 10 * math.log10((s_pow / n_pow).item())


def load_history() -> dict | None:
    path = os.path.join("./results", "training_history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── Logo helpers (one pixel per payload bit, so the whole logo fits) ───────────
def logo_side(num_bits: int) -> int:
    """Side length of the square logo that exactly fills the payload (0 if not square)."""
    side = math.isqrt(num_bits)
    return side if side * side == num_bits else 0


def logo_to_bits(img_array, side: int) -> torch.Tensor:
    flat = np.asarray(img_array).reshape(-1)[: side * side]
    return torch.tensor((flat >= 128).astype(np.float32))


def bits_to_logo(bits, side: int) -> np.ndarray:
    b = (torch.as_tensor(bits, dtype=torch.float32).detach().cpu() >= 0.5).float().numpy()[: side * side]
    return (b.reshape(side, side) * 255).astype(np.uint8)


def verdict_card(kind: str, title: str, detail: str = ""):
    """Large result card. kind: ok (green), warn (amber), bad (red) or none (grey)."""
    icon = {"ok": "✅", "warn": "⚠️", "bad": "❌", "none": "🔎"}[kind]
    st.markdown(f'<div class="verdict verdict-{kind}"><h3>{icon} {title}</h3><p>{detail}</p></div>',
                unsafe_allow_html=True)


def block_average_attack(wav: torch.Tensor, strength: float) -> torch.Tensor:
    """Key-free removal attack (same as speed_test.average_out): the mean of all 1-second blocks,
    in the carrier band and divided by loudness, estimates a watermark that repeats every second.
    Subtract it, scaled by strength."""
    import torch.nn.functional as F
    L, x = cfg.SEGMENT_LEN, wav.squeeze()
    n = x.shape[-1] // L
    f = torch.fft.rfftfreq(x.shape[-1], 1.0 / cfg.SAMPLE_RATE)
    band = torch.fft.irfft(torch.fft.rfft(x) * ((f >= 150) & (f <= 3800)), n=x.shape[-1])
    env = torch.sqrt(F.avg_pool1d(x.pow(2)[None, None], 1025, stride=1, padding=512,
                                  count_include_pad=False).squeeze() + 1e-5)
    template = (band / env)[:n * L].reshape(n, L).mean(0)
    y = x.clone()
    y[:n * L] -= strength * template.repeat(n) * env[:n * L]
    return y.clamp(-1.0, 1.0).unsqueeze(0)


def run_detect_on_bytes(system, wav_data: bytes, suffix: str = ".wav", **kw) -> dict:
    """Run the real detector on in-memory audio bytes (writes a temp file, always cleans it up)."""
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as t:
            t.write(wav_data)
            path = t.name
        return system.detect(path, **kw)
    finally:
        if path and os.path.exists(path):
            os.unlink(path)


def detector_view(system, wav: torch.Tensor):
    """What the detector sees in a file: the presence score of every second, and how strongly the file
    correlates with each of the 16 secret-key carriers (average over all seconds). No original file needed."""
    L = system.cfg.SEGMENT_LEN
    offset, _ = system.sync_offset(wav)
    wav = wav[:, offset:]
    dec, pres, corr = system.decoder, [], []
    with torch.no_grad():
        for i in range(wav.shape[-1] // L):
            seg = wav[:, i * L:(i + 1) * L].unsqueeze(0).to(system.device)
            _, p = dec.forward_full(seg)
            z = (seg + dec.front(seg)).squeeze(1)
            z = z / (z.std(dim=-1, keepdim=True) + 1e-6)
            pres.append(float(torch.sigmoid(p)))
            corr.append(((z @ dec.carriers.t()) / math.sqrt(z.shape[-1])).squeeze(0).cpu())
    if not pres:
        return [], []
    return pres, torch.stack(corr).mean(0).tolist()


@st.cache_data(show_spinner="Checking the file for an existing watermark...", max_entries=16)
def scan_existing_watermark(data: bytes, suffix: str, protected: bool = False) -> dict | None:
    """Run the detector once per uploaded file (cached by content and mode). None if the file can't be read.
    The speed search is skipped: on a clean file it is the slow part, and the Detect page still runs it."""
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as t:
            t.write(data)
            path = t.name
        return (get_protected() if protected else get_system()[0]).detect(path, speed_search=False)
    except Exception:
        return None
    finally:
        if path and os.path.exists(path):
            os.unlink(path)


def warn_if_already_watermarked(uploaded) -> bool:
    """Embedding on top of an existing watermark mixes the two payloads (same carriers), so both become
    unreadable. Warn before the user embeds. Returns True when a watermark was found."""
    result = scan_existing_watermark(uploaded.getvalue(), upload_suffix(uploaded), PROTECTED)
    if not result or not result.get("detected"):
        return False
    who = (f"it decodes as Owner ID {result['owner_id']}" if result.get("owner_id") is not None
           else "its Owner ID cannot be read")
    st.warning(
        f"⚠️ This file already carries a watermark ({who}, "
        f"presence score {result['presence']:.2f}). Embedding another watermark on top mixes the two, "
        "so neither can be read correctly afterwards. Upload the original, clean file instead."
    )
    return True


def show_detection_badge(result: dict, expected_id: int | None = None):
    """Small coloured verdict used by the Embed page proof panel."""
    pres = result.get("presence")
    pres_txt = f" (presence score {pres:.2f})" if pres is not None else ""
    if result.get("detected"):
        if expected_id is None:
            st.error(f"Watermark reported, Owner ID {result['owner_id']}{pres_txt}. "
                     "On a clean file this would be a false alarm.")
        elif result.get("owner_id") is None:
            st.warning(f"Watermark found, but the Owner ID could not be read{pres_txt}")
        elif result["owner_id"] == expected_id:
            st.success(f"Watermark found. Owner ID {result['owner_id']}{pres_txt}")
        else:
            st.warning(f"Watermark found but ID {result['owner_id']} differs from {expected_id}{pres_txt}")
    else:
        if expected_id is None:
            st.success(f"No watermark found{pres_txt}")
        else:
            st.error(f"Watermark NOT found{pres_txt}")


# ── NEW: Spectrogram helpers ───────────────────────────────────────────────────
def compute_mel_spectrogram(waveform: torch.Tensor, sr: int = 16000):
    """Return a mel-spectrogram in dB as a numpy array."""
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=512, hop_length=128, n_mels=64
    )
    mel = transform(waveform.unsqueeze(0) if waveform.dim() == 1 else waveform)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
    return mel_db.squeeze().numpy()


def spectrogram_comparison_fig(orig: torch.Tensor, wm: torch.Tensor, sr: int = 16000):
    """Original / watermarked / watermark-only mel spectrograms, all on ONE dB scale.

    Using the same colour scale for all three panels shows honestly how much quieter
    the added watermark is than the music, and in which frequency bands it sits."""
    S_orig = compute_mel_spectrogram(orig.squeeze(), sr)
    S_wm   = compute_mel_spectrogram(wm.squeeze(), sr)
    S_diff = compute_mel_spectrogram((wm - orig).squeeze(), sr)

    vmax = float(max(S_orig.max(), S_wm.max()))
    vmin = vmax - 80.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Mel-spectrogram analysis (same dB scale in all panels)", fontsize=13, fontweight="bold")
    for ax, S, title in zip(axes, (S_orig, S_wm, S_diff),
                            ("Original", "Watermarked", "Watermark only (watermarked − original)")):
        im = ax.imshow(S, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Time frame"); ax.set_ylabel("Mel bin (low → high)")
        plt.colorbar(im, ax=ax, label="dB")
    plt.tight_layout()
    return fig, S_diff


def band_energy(orig: torch.Tensor, wm: torch.Tensor, sr: int = 16000, n_fft: int = 2048):
    """Average power spectrum (dB) of the music and of the added watermark, per frequency."""
    def psd(x):
        x = x.squeeze().numpy()
        frames = [x[i:i + n_fft] * np.hanning(n_fft) for i in range(0, len(x) - n_fft, n_fft // 2)]
        P = np.mean(np.abs(np.fft.rfft(np.array(frames), axis=1)) ** 2, axis=0)
        return P
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    P_music = psd(orig)
    P_wm    = psd(wm - orig)
    return freqs, P_music, P_wm


# ── Sidebar navigation ─────────────────────────────────────────────────────────
def _logo_html(width_px=120):
    """Project logo (logo.png next to this file) as an inline image; falls back to the music emoji if it is missing."""
    import base64
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png"), "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return f'<img src="data:image/png;base64,{b64}" alt="AudioSeal logo" style="width:{width_px}px;height:auto">'
    except OSError:
        return '<span style="font-size:36px">🎵</span>'


with st.container(key="theme_switch"):
    st.toggle("🌙 Dark mode", key="dark_mode")

st.sidebar.markdown(f"""
<div style="text-align:center; padding:16px 0 8px">
  {_logo_html(120)}
  <h2 class="brand-title" style="font-size:17px;line-height:1.25">Machine Learning Based Audio Watermarking</h2>
  <p class="brand-sub">for Digital Copyright Protection</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔒 Embed Watermark",
        "🔍 Detect / Verify",
        "📊 Training Metrics",
        "⚔️ Robustness Test",
        "🔬 Spectrogram Analysis",
    ],
    label_visibility="collapsed",
)

st.sidebar.divider()

# Model status
system, cfg, device, meta = get_system()
if meta["loaded"]:
    st.sidebar.success(f"✅ Model loaded\nEpoch {meta['epoch']} · BER {meta['val_ber']:.4f}")
else:
    st.sidebar.warning("⚠️ No checkpoint found\nRun train_v3.py to train first.")

st.sidebar.caption(f"Device: {device} · Bits: {cfg.NUM_BITS}")
st.sidebar.caption(f"🔑 Secret key ID: {meta['key_id']}")

st.sidebar.divider()
with st.sidebar.container(key="protect_switch"):
    PROTECTED = st.toggle(
        "🛡️ Protected mode", key="protected_mode",
        help="Scrambles the Owner ID differently in every second under the secret key, so the watermark "
             "cannot be removed by averaging its repeating seconds. The Owner ID is 12 bits (0–4095) instead "
             "of 16, and 3-second clips report a watermark without an ID. Applies to Embed and Detect / Verify; "
             "a file must be read in the same mode it was embedded in.")
active = get_protected() if PROTECTED else system      # detector/embedder used by Embed and Detect / Verify
ID_BITS = active.id_bits if PROTECTED else cfg.NUM_BITS
MAX_ID = 2 ** ID_BITS - 1
st.sidebar.markdown(
    f'<span class="mode-badge">{"🛡️ Protected · 12-bit ID" if PROTECTED else "Standard · 16-bit ID"}</span>',
    unsafe_allow_html=True)


# ── Reusable pieces: logo and picture tools live inside Embed and Detect ──────────
def logo_ctx():
    """Logo geometry and drawing helper shared by the logo embed and detect views."""
    side = logo_side(cfg.NUM_BITS)
    if side == 0:
        st.error(f"This model carries {cfg.NUM_BITS} bits, which is not a square number, so no square logo fits it.")
        st.stop()

    PRESETS = {}
    if side == 4:
        PRESETS = {
            "Letter C": np.array([[1,1,1,1],[1,0,0,0],[1,0,0,0],[1,1,1,1]], dtype=np.uint8) * 255,
            "Frame":    np.array([[1,1,1,1],[1,0,0,1],[1,0,0,1],[1,1,1,1]], dtype=np.uint8) * 255,
            "X mark":   np.array([[1,0,0,1],[0,1,1,0],[0,1,1,0],[1,0,0,1]], dtype=np.uint8) * 255,
            "Checker":  np.array([[1,0,1,0],[0,1,0,1],[1,0,1,0],[0,1,0,1]], dtype=np.uint8) * 255,
        }

    def draw_logo(arr, title=None, size=2.0):
        fig_l, ax_l = plt.subplots(figsize=(size, size))
        # 'on' pixels (255) are drawn dark so the logo is visible on the white page
        ax_l.imshow(arr, cmap="Greys", vmin=0, vmax=255, interpolation="nearest")
        n = np.asarray(arr).shape[0]
        ax_l.set_xticks(np.arange(-0.5, n, 1), minor=True); ax_l.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax_l.grid(which="minor", color="#B0B0B0", lw=0.8)
        ax_l.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        if title:
            ax_l.set_title(title, fontsize=10)
        return fig_l
    return side, PRESETS, draw_logo


def picture_controls():
    """Controls for the optional visible spectrogram picture. Returns a dict, or None if nothing is chosen yet."""
    from PIL import Image as PILImage, ImageDraw, ImageFont
    st.caption("Visible watermark: for show, not for protection. Anyone who opens the file in a spectrogram viewer "
               "sees the picture, so it can be filtered out, and MP3/AAC compression can fade it. The real protection is "
               "the hidden Owner ID above.")
    art_src = st.radio("What to draw", ["Type text", "Upload a logo or picture"], horizontal=True, key="art_src",
                       format_func=lambda s: {"Type text": "✍️ Type text", "Upload a logo or picture": "🖼️ Upload a logo or picture"}[s])
    art_img = None
    if art_src == "Type text":
        art_text = st.text_input("Text", value="FYP TEST", max_chars=24, key="art_text",
                                 placeholder="Put your text here")
        if art_text.strip():
            H, Wd = 160, 1200
            canvas = PILImage.new("L", (Wd, H), 0)
            font = None
            for fp in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
                       "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
                try:
                    font = ImageFont.truetype(fp, 120); break
                except Exception:
                    pass
            if font is None:
                font = ImageFont.load_default(size=120)
            d = ImageDraw.Draw(canvas)
            bbox = d.textbbox((0, 0), art_text, font=font)
            d.text(((Wd - (bbox[2] - bbox[0])) / 2 - bbox[0], (H - (bbox[3] - bbox[1])) / 2 - bbox[1]),
                   art_text, fill=255, font=font)
            tb = canvas.getbbox()
            art_img = canvas.crop(tb) if tb else canvas
    else:
        art_pic = st.file_uploader("Logo or picture (PNG, JPG)", type=["png", "jpg", "jpeg"], key="art_pic")
        if art_pic:
            im = PILImage.open(art_pic)
            if im.mode in ("RGBA", "LA"):
                bg = PILImage.new("RGBA", im.size, (255, 255, 255, 255))
                bg.alpha_composite(im.convert("RGBA")); im = bg
            art_img = im.convert("L")
            if np.asarray(art_img).mean() > 127:      # dark logo on a light background: make the ink bright
                art_img = PILImage.eval(art_img, lambda v: 255 - v)
    ca, cb, cc = st.columns(3)
    start = ca.number_input("Start at (seconds)", 0.0, 600.0, 1.0, 0.5, key="art_start")
    dur = cb.slider("Picture length (seconds)", 2.0, 12.0, 5.0, 0.5, key="art_dur")
    level = cc.slider("Picture level below the music (dB)", 10, 40, 20, 1, key="art_level",
                      help="Smaller number = brighter picture but easier to hear. Larger = quieter and fainter.")
    lo, hi = st.slider("Frequency band for the picture (Hz)", 3900, 7900, (4200, 7600), 100, key="art_band",
                       help="Kept above 3,800 Hz so it does not touch the hidden watermark carriers (150–3,800 Hz).")
    if art_img is None:
        return None
    st.image(art_img, caption="This is what will be drawn (top of the picture = high frequency)", width=300)
    return {"img": art_img, "start": float(start), "dur": float(dur), "level": float(level), "lo": int(lo), "hi": int(hi)}


def apply_picture(base, p):
    """Turn the picture into sound (inverse STFT + Griffin-Lim) and add it to base (1, N). Returns (out, start, dur)."""
    from PIL import Image as PILImage
    sr = cfg.SAMPLE_RATE
    n_fft, hop = 512, 128
    base = base.detach().float().reshape(1, -1)
    total = base.shape[-1]
    dur = min(p["dur"], total / sr)
    start = min(p["start"], max(0.0, total / sr - dur))
    s0, s1 = int(start * sr), int(start * sr) + int(dur * sr)
    if s1 - s0 < n_fft * 4:
        raise ValueError("The audio is too short for the picture.")
    b_lo = int(p["lo"] / (sr / n_fft)); b_hi = int(p["hi"] / (sr / n_fft))
    n_frames = (s1 - s0) // hop + 1
    pic = p["img"].resize((n_frames, b_hi - b_lo), PILImage.LANCZOS)
    mag2d = (np.asarray(pic, dtype=np.float32) / 255.0)[::-1] ** 1.5     # flip: top row = highest frequency
    target = np.zeros((n_fft // 2 + 1, n_frames), dtype=np.float32)
    target[b_lo:b_hi] = mag2d
    target_t = torch.from_numpy(target)
    win = torch.hann_window(n_fft)
    ang = torch.rand_like(target_t) * 2 * math.pi
    for _ in range(24):                                                    # Griffin-Lim: make the picture consistent
        sig = torch.istft(target_t * torch.exp(1j * ang), n_fft, hop, window=win, length=s1 - s0)
        ang = torch.angle(torch.stft(sig, n_fft, hop, window=win, return_complex=True))
    sig = torch.istft(target_t * torch.exp(1j * ang), n_fft, hop, window=win, length=s1 - s0)
    seg_rms = float(base[0, s0:s1].pow(2).mean().sqrt()) + 1e-8
    sig = sig / (float(sig.pow(2).mean().sqrt()) + 1e-8) * seg_rms * (10 ** (-p["level"] / 20))
    fade = torch.ones(s1 - s0); fl = min(int(0.05 * sr), (s1 - s0) // 4)
    fade[:fl] = torch.linspace(0, 1, fl); fade[-fl:] = torch.linspace(1, 0, fl)
    out = base.clone()
    out[0, s0:s1] += sig * fade
    peak = float(out.abs().max())
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out, start, dur


def picture_figs(orig_w, out, start, dur):
    """Before / after spectrograms on the same scale, plus a zoom on the picture window."""
    sr = cfg.SAMPLE_RATE
    n_fft, hop = 512, 128
    win = torch.hann_window(n_fft)

    def _stft_db(x):
        S = torch.stft(x.detach().float().reshape(-1), n_fft, hop, window=win, return_complex=True).abs().numpy()
        return 20 * np.log10(S + 1e-6)
    S_b, S_o = _stft_db(orig_w), _stft_db(out)
    vmax = float(max(S_b.max(), S_o.max())); vmin = vmax - 80.0
    fig_art, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for ax, S, ttl in ((a1, S_b, "Original"), (a2, S_o, "With the picture drawn in")):
        im_ = ax.imshow(S, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax,
                        extent=[0, S.shape[1] * hop / sr, 0, sr / 2])
        ax.set_title(ttl, fontsize=11); ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
        plt.colorbar(im_, ax=ax, label="dB")
    f0, f1 = int(start * sr / hop), int((start + dur) * sr / hop)
    im_ = a3.imshow(S_o[:, f0:f1], aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax,
                    extent=[start, start + dur, 0, sr / 2])
    a3.set_title("Zoom on the picture window", fontsize=11); a3.set_xlabel("Time (s)"); a3.set_ylabel("Frequency (Hz)")
    plt.colorbar(im_, ax=a3, label="dB")
    plt.tight_layout()
    return fig_art


# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    page_hero(_logo_html(64).replace("<img ", '<img class="hero-logo" '), "Machine Learning Based Audio Watermarking",
              "for Digital Copyright Protection &nbsp;|&nbsp; FYP Project")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Sample Rate", f"{cfg.SAMPLE_RATE // 1000}k Hz")
    with col2:
        st.metric("Payload Bits", cfg.NUM_BITS)
    with col3:
        st.metric("Segment Length", f"{cfg.SEGMENT_SECS}s")
    with col4:
        model_status = "Ready" if meta["loaded"] else "Not Trained"
        st.metric("Model Status", model_status)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🏗️ Architecture")
        st.markdown("""
| Component | Role |
|-----------|------|
| **Carriers** | One secret pseudo-random noise pattern per payload bit, generated from the private key (150–3800 Hz, spread-spectrum) |
| **Encoder** | Small CNN decides where and how loudly to hide the carriers, following the music's loudness |
| **Decoder** | Learned filter + correlation with the carriers, giving the payload bits and a "watermark present" score |
| **Attack Layer** | 8 simulated degradations to test robustness (6 of them used in training) |
| **Protected mode** | Optional: scrambles the Owner ID differently in every second under the key, so averaging the seconds cannot remove it |
        """)

    with c2:
        st.subheader("🚀 How to Use")
        st.markdown("""
1. **Train the model** with `python train_v3.py` (writes `checkpoints/best_model.pt`)
2. **Embed** — upload an audio file (WAV, MP3, M4A, FLAC, OGG) and set one Owner ID, either by typing a number or by picking a logo (the logo is the same 16 bits). Optionally draw a visible picture or text in the spectrogram of the same file
3. **Detect/Verify** — upload any audio to read its Owner ID (also shown as a logo) or verify a claimed ID
4. **Robustness** — simulate 8 attacks and measure detection accuracy
5. **Spectrogram** — visually inspect WHERE the watermark sits in frequency space
        """)

    st.divider()
    st.subheader("⚙️ Current Configuration")
    cfg_data = {
        "Sample Rate": cfg.SAMPLE_RATE,
        "Segment Length (samples)": cfg.SEGMENT_LEN,
        "Payload Bits": cfg.NUM_BITS,
        "CNN Channels": cfg.CHANNELS,
        "Training script": "train_v3.py",
        "Checkpoint Dir": cfg.CHECKPOINT_DIR,
        "Results Dir": cfg.RESULTS_DIR,
    }
    st.table({k: str(v) for k, v in cfg_data.items()})


# ══════════════════════════════════════════════════════════════════════════════
# EMBED WATERMARK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔒 Embed Watermark":
    page_hero("🔒", "Embed Watermark", "Hide one Owner ID in your audio, with an optional visible picture.")

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running `train_v3.py`.")
        st.stop()

    uploaded = st.file_uploader("Upload Audio File", type=AUDIO_TYPES, key="embed_upload")

    # ── 1. Owner ID: a number, or a logo (the logo's pixels ARE the ID bits) ──────────
    st.subheader("1. Owner ID")
    side_l = logo_side(ID_BITS)                       # 4 for the 16-bit standard mode, 0 for the 12-bit protected mode
    owner_id = None
    col_id, col_logo = st.columns([2, 1])
    with col_id:
        if side_l:
            id_mode = st.radio("How do you want to set the Owner ID?",
                               ["Type a number", "Pick a logo (the logo becomes the Owner ID)"],
                               horizontal=True, key="embed_idmode",
                               format_func=lambda s: ("🔢 " if s == "Type a number" else "🎨 ") + s)
        else:
            id_mode = "Type a number"
        if id_mode == "Type a number":
            owner_id = st.number_input(f"Owner ID (type any number from 0 to {MAX_ID})", min_value=0, max_value=MAX_ID,
                                       value=None, step=1, key=f"embed_id_v2_{ID_BITS}",
                                       placeholder="Type the ID number here",
                                       help=f"Integer 0–{MAX_ID} encoded as {ID_BITS} bits")
        else:
            _s, PRESETS, _draw = logo_ctx()
            options = ["Use preset symbol", "Upload image"] if PRESETS else ["Upload image"]
            logo_source = st.radio("Logo source", options, horizontal=True, key="embed_logosrc",
                                   format_func=lambda s: ("🔣 " if s == "Use preset symbol" else "📤 ") + s)
            logo_array = None
            if logo_source == "Use preset symbol":
                preset = st.selectbox("Symbol", list(PRESETS.keys()), key="embed_preset")
                logo_array = PRESETS[preset]
            else:
                logo_upload = st.file_uploader(f"Upload an image (PNG/JPG), it is resized to {side_l}x{side_l}",
                                               type=["png", "jpg", "jpeg"], key="embed_logoimg")
                if logo_upload:
                    from PIL import Image as PILImage
                    logo_array = np.array(PILImage.open(logo_upload).convert("L").resize((side_l, side_l)))
                else:
                    st.caption("A simple black-and-white picture works best.")
            if logo_array is not None:
                lb = logo_to_bits(logo_array, side_l).numpy().astype(int)
                owner_id = int(sum(int(b) << i for i, b in enumerate(lb)))
                st.success(f"This logo is Owner ID **{owner_id}**.")
        if PROTECTED:
            st.caption("🛡️ Protected mode: the ID is scrambled differently in every second. "
                       "Read the file back with protected mode on.")
    with col_logo:
        if owner_id is None:
            st.caption("Type an Owner ID number, or pick a logo, to continue.")
        else:
            st.caption(f"Binary: `{format(int(owner_id), f'0{ID_BITS}b')}`")
            if side_l:
                _s, _p, draw_logo = logo_ctx()
                arr = np.array([(int(owner_id) >> k) & 1 for k in range(side_l * side_l)]).reshape(side_l, side_l) * 255
                fig_id = draw_logo(arr, f"Owner ID {int(owner_id)} as a logo", size=1.8)
                st.pyplot(fig_id, use_container_width=False)
                plt.close(fig_id)

    # ── 2. Optional visible picture ───────────────────────────────────────────────────
    st.subheader("2. Visible picture (optional)")
    add_pic = st.checkbox("Also draw a picture or text in the spectrogram (visible, for show)", key="embed_addpic")
    pic = picture_controls() if add_pic else None

    # ── 3. Export format ────────────────────────────────────────────────────────────────
    st.subheader("3. Save the watermarked file as")
    export_fmt = st.radio("File format", list(EXPORT_FORMATS), horizontal=True, key="embed_fmt",
                          format_func=lambda k: EXPORT_FORMATS[k][0], label_visibility="collapsed")
    if export_fmt in ("mp3", "m4a", "ogg"):
        st.caption("Lossy formats make the file smaller. The hidden Owner ID still survives (tested on MP3 and AAC), "
                   "but a visible picture can fade. Use WAV or FLAC if you want the picture to stay sharp.")
    st.caption("The output is mono, 16 kHz, which is what the model works on.")

    if uploaded:
        st.audio(uploaded, format=uploaded.type or "audio/wav")
        warn_if_already_watermarked(uploaded)

        not_ready = owner_id is None or (add_pic and pic is None)
        if add_pic and pic is None:
            st.info("Type some text or upload a picture to draw, or untick the picture box.")
        if st.button("🔒 Embed Watermark", type="primary", use_container_width=True, disabled=not_ready):
            # temp copy only when embedding, so reruns of the page do not leave files behind
            with tempfile.NamedTemporaryFile(suffix=upload_suffix(uploaded), delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            with st.spinner("Embedding watermark..."):
                try:
                    wm_hidden, orig_tensor = active.embed(tmp_path, int(owner_id))
                    if orig_tensor.shape[-1] < cfg.SEGMENT_LEN:
                        st.error("The audio is shorter than 1 second, so nothing was embedded. Use a longer file.")
                        st.stop()

                    p_start = p_dur = None
                    if pic is not None:
                        wm_tensor, p_start, p_dur = apply_picture(wm_hidden, pic)
                        wm_tensor = wm_tensor.reshape(wm_hidden.shape)
                    else:
                        wm_tensor = wm_hidden

                    snr = snr_db(orig_tensor, wm_tensor)
                    delta = (wm_tensor - orig_tensor).abs().max().item()

                    st.success("Watermark embedded successfully!" if pic is None else
                               "Watermark embedded successfully, with the picture drawn in!")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("SNR", f"{snr:.2f} dB", delta=f"{'✅ Good' if snr > 25 else '⚠️ Low'}")
                    m2.metric("Max Perturbation", f"{delta:.5f}")
                    m3.metric("Owner ID", int(owner_id))

                    wm_bytes   = wav_bytes(wm_tensor, cfg.SAMPLE_RATE)
                    orig_bytes = wav_bytes(orig_tensor, cfg.SAMPLE_RATE)

                    # Encode in the chosen format, then self-check THAT file (what the user will really download)
                    fmt_label, fmt_ext, fmt_mime = EXPORT_FORMATS[export_fmt]
                    export_bytes = encode_audio(wm_tensor, cfg.SAMPLE_RATE, export_fmt)

                    # Self-check: read the Owner ID back from the file that is about to be downloaded
                    res_wm = run_detect_on_bytes(active, export_bytes, suffix="." + fmt_ext)
                    got = res_wm.get("owner_id")
                    conf = res_wm.get("confidence")
                    conf_txt = f", confidence {conf*100:.0f}%" if conf is not None else ""
                    if res_wm.get("detected") and got == int(owner_id):
                        verdict_card("ok", "Self-check passed",
                                     f"The Owner ID read back from the {fmt_ext.upper()} file is {got}{conf_txt}. "
                                     "This checks the file you are about to download, as it is now. "
                                     "Open Detect / Verify for the full report or Robustness Test for attacks.")
                    elif res_wm.get("detected") and got is not None:
                        verdict_card("warn", "Self-check: different ID read",
                                     f"The file reads as Owner ID {got}, not {int(owner_id)}. Try a longer or louder song.")
                    else:
                        verdict_card("bad", "Self-check failed",
                                     "The watermark could not be read back from this file. "
                                     "Try a longer or louder song before you use it.")

                    # 1. Proof: run the real detector on the clean file and on the watermarked file
                    st.subheader("Proof: original vs watermarked")
                    st.caption("The same detector is run on both files. The watermark is inaudible, "
                               "so detection is the evidence that it is there.")
                    # the upload scan already read the clean file (cached), so no second slow detection run
                    res_orig = (scan_existing_watermark(uploaded.getvalue(), upload_suffix(uploaded), PROTECTED)
                                or active.detect(tmp_path, speed_search=False))
                    pc1, pc2 = st.columns(2)
                    with pc1:
                        st.markdown("**Original (clean) file**")
                        show_detection_badge(res_orig, expected_id=None)
                    with pc2:
                        st.markdown("**Watermarked file**")
                        show_detection_badge(res_wm, expected_id=int(owner_id))

                    # 2. Make the hidden signal audible by amplifying it
                    delta = wm_tensor - orig_tensor
                    peak  = delta.abs().max().item()
                    gain  = min(0.8 / (peak + 1e-8), 1000.0)
                    diff_bytes = wav_bytes(torch.clamp(delta * gain, -1.0, 1.0), cfg.SAMPLE_RATE)

                    st.subheader("Listen: what was added")
                    a1, a2, a3 = st.columns(3)
                    a1.markdown("**Original**");    a1.audio(orig_bytes, format="audio/wav")
                    a2.markdown("**Watermarked**"); a2.audio(wm_bytes,   format="audio/wav")
                    a3.markdown(f"**Watermark only (x{gain:.0f} louder)**")
                    a3.audio(diff_bytes, format="audio/wav")
                    st.caption("The first two should sound the same. The third is only the added signal, "
                               "turned up so you can hear that something really was embedded.")

                    # 3. Waveforms (the added signal is drawn on the same scale as the music)
                    st.subheader("Waveform Comparison")
                    fig = waveform_fig(orig_tensor, wm_tensor, cfg.SAMPLE_RATE)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    fig_d, ax_d = plt.subplots(figsize=(10, 2.5))
                    t_axis = np.arange(delta.shape[-1]) / cfg.SAMPLE_RATE
                    ax_d.plot(t_axis, delta.squeeze().numpy(), color=RED, lw=0.5)
                    ax_d.set_ylim(-1, 1)
                    ax_d.set_title("Added watermark signal (watermarked - original), same scale as the audio", fontsize=10)
                    ax_d.set_xlabel("Time (s)"); ax_d.set_ylabel("Amplitude")
                    ax_d.set_facecolor(CHART_BG)
                    plt.tight_layout()
                    st.pyplot(fig_d, use_container_width=True)
                    plt.close(fig_d)

                    if pic is not None:
                        st.caption("📌 The picture is drawn in the spectrogram. See it on the Spectrogram Analysis page, "
                                   "or open the downloaded WAV in Audacity (Spectrogram view). If it is too faint, "
                                   "lower the dB number; if you can hear a hiss, raise it.")

                    st.subheader("Download")
                    st.download_button(
                        f"⬇️ Download Watermarked Audio ({fmt_ext.upper()})",
                        data=export_bytes,
                        file_name=f"{'protected' if PROTECTED else 'watermarked'}_"
                                  f"{os.path.splitext(uploaded.name)[0]}.{fmt_ext}",
                        mime=fmt_mime,
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Error during embedding: {e}")
                finally:
                    os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# DETECT / VERIFY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Detect / Verify":
    page_hero("🔍", "Detect / Verify Watermark", "Read the hidden Owner ID from any audio, or check a claimed ID.")
    st.caption("Upload audio to detect watermarks or verify ownership.")

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running `train_v3.py`.")
        st.stop()

    tab_detect, tab_verify = st.tabs(["🔎 Auto Detect", "✅ Verify Ownership"])

    with tab_detect:
        col_d1, col_d2 = st.columns([2, 1])
        with col_d1:
            uploaded_d = st.file_uploader("Upload Audio to Detect", type=AUDIO_TYPES, key="detect_upload")
        with col_d2:
            st.caption("No ID to type here: the detector reads the Owner ID from the file and shows it. "
                       "To check a specific claimed ID, use the **Verify Ownership** tab.")
        check_claim, claimed_d = False, None
        if uploaded_d:
            st.audio(uploaded_d, format=uploaded_d.type or "audio/wav")
            if st.button("🔎 Run Detection", type="primary", use_container_width=True):
                with tempfile.NamedTemporaryFile(suffix=upload_suffix(uploaded_d), delete=False) as tmp:
                    tmp.write(uploaded_d.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Detecting watermark..."):
                        result = active.detect(tmp_path)
                        # A protected file read in standard mode gives scrambled bits: a confident presence
                        # score but a low-confidence ID. Check protected mode before showing that ID.
                        switched = False
                        if not PROTECTED and result.get("detected") and result.get("confidence", 1) < 0.5:
                            alt = get_protected().detect(tmp_path, speed_search=False)
                            if alt.get("owner_id") is not None:
                                result, switched = alt, True
                    if switched:
                        st.info("🛡️ This file was embedded in protected mode, so it was read with protected mode. "
                                "Turn protected mode on in the sidebar to verify protected files directly.")

                    if result.get("detected") and result.get("owner_id") is None:
                        # protected mode: watermark present, but the ID could not be unscrambled reliably
                        verdict_card("warn", "Watermark found, Owner ID unreadable",
                                     f"{result.get('reason', '')}. The detector does not guess an ID it cannot "
                                     f"trust (presence score {result.get('presence', 0):.2f})."
                                     + ("" if "too short" in result.get("reason", "") else
                                        " If the file was embedded in standard mode, turn protected mode off."))
                        show_sync_note(result)
                    elif result.get("detected"):
                        detected_id = int(result["owner_id"])
                        claim = int(claimed_d) if claimed_d is not None else None
                        if check_claim and detected_id == claim:
                            verdict_card("ok", "Ownership confirmed",
                                         f"The watermark matches the claimed Owner ID {claim}.")
                        elif check_claim:
                            diff_bits = bin(detected_id ^ claim).count("1")
                            verdict_card("bad", f"Not from Owner ID {claim}",
                                         f"The watermark belongs to Owner ID {detected_id} "
                                         f"({diff_bits} of {len(result['pred_bits'])} bits differ)."
                                         + ("" if PROTECTED or switched else " If the file was embedded in "
                                            "protected mode, turn protected mode on and check again."))
                        else:
                            verdict_card("ok", f"Watermark found: Owner ID {detected_id}",
                                         "This audio carries a watermark from this system.")
                        show_sync_note(result)
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Detected Owner ID", result["owner_id"])
                        c2.metric("Confidence", f"{result['confidence']*100:.1f}%")
                        c3.metric("Presence score", f"{result.get('presence', 0):.2f}")

                        # the Owner ID bits can also be read as a small logo (pixel k = bit k)
                        if logo_side(ID_BITS):
                            _sl, _pl, draw_logo_d = logo_ctx()
                            lg1, lg2 = st.columns([1, 3])
                            with lg1:
                                fig_lg = draw_logo_d(bits_to_logo(result["bit_probs"], _sl), "Owner ID as a logo", size=2.0)
                                st.pyplot(fig_lg, use_container_width=False)
                                plt.close(fig_lg)
                            lg2.caption("The 16 bits of the Owner ID are also shown here as a 4x4 black-and-white logo "
                                        "(one pixel per bit). Files made with a logo on the Embed page show that logo here.")

                        st.subheader("Bit Probabilities")
                        probs = np.array(result["bit_probs"])
                        bits  = np.array(result["pred_bits"])
                        fig, ax = plt.subplots(figsize=(12, 3))
                        colors  = [BLUE if p >= 0.5 else LIGHT_BLUE for p in probs]   # bit value, not right/wrong
                        ax.bar(range(len(probs)), probs, color=colors, edgecolor="white")
                        ax.axhline(0.5, color=NAVY, ls="--", lw=1.5, label="Decision boundary (0.5)")
                        ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit = 1)")
                        ax.set_title(f"Decoded Payload  ·  Owner ID = {result['owner_id']}"
                                     + ("  ·  unscrambled Owner ID bits" if PROTECTED else ""), pad=10)
                        ax.set_facecolor(CHART_BG); ax.set_ylim(0, 1.15)
                        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
                        for i, (p, b) in enumerate(zip(probs, bits)):
                            ax.text(i, p + 0.03, str(b), ha="center", fontsize=8, fontweight="bold")
                        plt.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        if "presence" in result:
                            detail = f"{result.get('reason', 'No watermark found')}. This file looks clean."
                            if check_claim:
                                detail += f" It is not from Owner ID {int(claimed_d)}: it carries no watermark at all."
                            if PROTECTED:
                                detail += " If it was watermarked in standard mode, turn protected mode off."
                            verdict_card("none", "No watermark", detail)
                        else:
                            st.warning(f"Could not analyse the file: {result.get('reason', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Detection error: {e}")
                finally:
                    os.unlink(tmp_path)

    with tab_verify:
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            uploaded_v = st.file_uploader("Upload Audio to Verify", type=AUDIO_TYPES, key="verify_upload")
        with col_v2:
            expected_id = st.number_input("Claimed Owner ID (type the ID number)", min_value=0, max_value=MAX_ID,
                                          value=None, step=1, placeholder="Type the ID number here",
                                          key=f"verify_id_v2_{ID_BITS}")
            hamming_thr = st.slider("Hamming Threshold", 0, ID_BITS, 0, key=f"verify_thr_{ID_BITS}",
                                    help="Max bit errors allowed to confirm ownership. Keep it at 0 for an "
                                         "exact ID match: neighbouring IDs such as 2024 and 2025 differ "
                                         "in only 1 bit, so a higher value can confuse them.")

        if uploaded_v:
            st.audio(uploaded_v, format=uploaded_v.type or "audio/wav")
            if expected_id is None:
                st.info("Type a claimed Owner ID above to verify.")
            if st.button("✅ Verify Ownership", type="primary", use_container_width=True, disabled=expected_id is None):
                with tempfile.NamedTemporaryFile(suffix=upload_suffix(uploaded_v), delete=False) as tmp:
                    tmp.write(uploaded_v.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Verifying..."):
                        if PROTECTED:
                            # same fields as AudioWatermarkSystem.verify, computed on the unscrambled ID bits
                            result = active.detect(tmp_path)
                            if result.get("owner_id") is not None:
                                ham = bin(result["owner_id"] ^ int(expected_id)).count("1")
                                result.update(owner_id_detected=result["owner_id"], owner_id_expected=int(expected_id),
                                              hamming_dist=ham, ber=ham / ID_BITS, verified=ham <= hamming_thr)
                        else:
                            result = system.verify(tmp_path, int(expected_id), hamming_thr)

                    verdict = result.get("verified", False)
                    if verdict:
                        verdict_card("ok", "Ownership verified",
                                     f"The audio belongs to Owner ID {int(expected_id)}.")
                        if result["owner_id_detected"] != int(expected_id):
                            st.warning(
                                f"Accepted only because of the Hamming threshold: the decoded ID is "
                                f"{result['owner_id_detected']}, which differs from {int(expected_id)} in "
                                f"{result['hamming_dist']} bit(s). Set the threshold to 0 for an exact match."
                            )
                    elif "hamming_dist" in result:
                        verdict_card("bad", "Ownership not verified",
                                     f"This audio is not from Owner ID {int(expected_id)}. Its watermark belongs to "
                                     f"Owner ID {result['owner_id_detected']} ({result['hamming_dist']} of "
                                     f"{ID_BITS} bits differ)."
                                     + ("" if PROTECTED else " If the file was embedded in protected mode, "
                                        "turn protected mode on and check again."))
                    elif result.get("detected"):
                        verdict_card("warn", "Watermark found, Owner ID unreadable",
                                     f"{result.get('reason', '')}. Ownership by Owner ID {int(expected_id)} "
                                     "cannot be confirmed or ruled out.")
                    else:
                        verdict_card("none", "Ownership not verified",
                                     f"This audio is not from Owner ID {int(expected_id)}: "
                                     f"{result.get('reason', 'no watermark found')}.")
                    show_sync_note(result)

                    if "hamming_dist" in result:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Expected ID", result["owner_id_expected"])
                        c2.metric("Detected ID",  result["owner_id_detected"])
                        c3.metric("Hamming Distance", result["hamming_dist"],
                                  delta=f"{'✅' if result['hamming_dist'] <= hamming_thr else '❌'}")
                        c4.metric("BER", f"{result['ber']:.4f}")

                        probs    = np.array(result["bit_probs"])
                        expected = [(int(expected_id) >> i) & 1 for i in range(len(probs))]
                        pred     = (probs >= 0.5).astype(int)
                        match    = (pred == expected)

                        fig, ax = plt.subplots(figsize=(12, 3))
                        bar_colors = [GREEN if m else RED for m in match]
                        bars = ax.bar(range(len(probs)), probs, color=bar_colors, edgecolor="white", alpha=0.85)
                        for i, (b, m) in enumerate(zip(bars, match)):   # pattern + mark, not colour alone
                            if not m:   # shade the whole column: a mismatched bit can have a near-zero bar
                                b.set_hatch("//")
                                ax.axvspan(i - 0.45, i + 0.45, facecolor=RED, alpha=0.12, hatch="//",
                                           edgecolor=RED, lw=0)
                            ax.text(b.get_x() + b.get_width() / 2, 1.04, "✓" if m else "✗", ha="center",
                                    fontsize=12, color=GREEN if m else RED, fontweight="bold")
                        ax.plot(range(len(probs)), expected, "s--", color=NAVY,
                                label="Expected bits", ms=7, lw=1.5)
                        ax.axhline(0.5, color="gray", ls=":", lw=1)
                        ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit=1)")
                        ax.set_title("Bit-level Comparison  (✓ green = match, ✗ red hatched = mismatch)", pad=18)
                        ax.set_facecolor(CHART_BG); ax.set_ylim(-0.1, 1.15)
                        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False)
                        plt.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                except Exception as e:
                    st.error(f"Verification error: {e}")
                finally:
                    os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING METRICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Training Metrics":
    page_hero("📊", "Training Metrics", "How the encoder and decoder learned during training.")
    st.caption("Training history written by `train_v3.py` to `results/training_history.json`.")

    history = load_history()

    if history is None:
        st.warning(
            "No `results/training_history.json` found. "
            "Add the following snippet at the end of your training loop in the notebook to export history:"
        )
        st.code("""
import json, os
with open(os.path.join(cfg.RESULTS_DIR, 'training_history.json'), 'w') as f:
    json.dump(history, f)
print('✅  Training history saved → results/training_history.json')
        """, language="python")

        results_dir = "./results"
        if os.path.exists(os.path.join(results_dir, "training_curves.png")):
            st.subheader("Training Curves (from last run)")
            st.image(os.path.join(results_dir, "training_curves.png"), use_container_width=True)
        if os.path.exists(os.path.join(results_dir, "robustness_eval.png")):
            st.subheader("Robustness Evaluation (from last run)")
            st.image(os.path.join(results_dir, "robustness_eval.png"), use_container_width=True)
        if os.path.exists(os.path.join(results_dir, "final_results.png")):
            st.subheader("Final Results (from last run)")
            st.image(os.path.join(results_dir, "final_results.png"), use_container_width=True)
        st.stop()

    epochs = list(range(1, len(history["train_loss"]) + 1))
    # Same rule as train_v3.py: only epochs whose watermark is quiet enough (val SNR >= 26 dB) can be "best"
    _ok = [i for i, v in enumerate(history.get("val_snr", [])) if v >= 26.0] or list(range(len(epochs)))
    best_ep = min(_ok, key=lambda i: history["val_ber"][i]) + 1

    final_ber = history["val_ber"][-1]
    best_ber  = history["val_ber"][best_ep - 1]
    final_snr = history["val_snr"][-1] if "val_snr" in history else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Epochs", len(epochs))
    c2.metric("Best Val BER", f"{best_ber:.4f}", delta=f"Epoch {best_ep}")
    c3.metric("Final Val BER", f"{final_ber:.4f}")
    if final_snr:
        c4.metric("Final SNR", f"{final_snr:.2f} dB")

    st.divider()

    def draw_training(upto):
        """Draw the six training panels using only the first `upto` epochs (so the curves can grow)."""
        E = epochs[:upto]
        H = {k: v[:upto] for k, v in history.items() if isinstance(v, list)}
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle(f"Training Curves (epoch {upto} of {len(epochs)})", fontsize=15, fontweight="bold")
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        def styled_ax(ax, title, ylabel):
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
            ax.set_facecolor(CHART_BG); ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(E, H["train_loss"], color=BLUE, lw=2, label="Train")
        ax1.plot(E, H["val_loss"],   color=RED,  lw=2, ls="--", label="Val")
        if upto >= best_ep:
            ax1.axvline(best_ep, color="gray", ls=":", alpha=0.7, label=f"Best (ep {best_ep})")
        styled_ax(ax1, "1. Total Loss", "Loss")

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(E, H["train_ber"], color=BLUE, lw=2, label="Train BER")
        ax2.plot(E, H["val_ber"],   color=RED,  lw=2, ls="--", label="Val BER")
        ax2.axhline(0.05, color="gray", ls=":", alpha=0.6, label="Target 5% BER")
        styled_ax(ax2, "2. Bit Error Rate", "BER")

        if "val_snr" in history:
            ax3 = fig.add_subplot(gs[0, 2])
            ax3.plot(E, H["train_snr"], color=GREEN, lw=2, label="Train SNR")
            ax3.plot(E, H["val_snr"],   color=TEAL,  lw=2, ls="--", label="Val SNR")
            ax3.axhline(30, color="gray", ls=":", alpha=0.6, label="Target 30 dB")
            styled_ax(ax3, "3. SNR (dB)", "SNR dB")

        if "loss_recon" in history:
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.plot(E, H["loss_recon"], color=BLUE,  lw=2, label="SNR penalty")
            ax4.plot(E, H["loss_bits"],  color=GREEN, lw=2, label="Bit accuracy")
            ax4.plot(E, H["loss_adv"],   color=AMBER, lw=2, label="Adversarial")
            styled_ax(ax4, "4. Loss Components", "Component Loss")

        if "val_presence_acc" in history:
            ax5 = fig.add_subplot(gs[1, 1])
            ax5.plot(E, H["val_presence_acc"], color=PURPLE, lw=2, label="Presence accuracy (val)")
            ax5.axhline(0.95, color="gray", ls=":", alpha=0.6, label="95% target")
            ax5.set_ylim(0.4, 1.02)
            styled_ax(ax5, "5. Watermark Presence Detection", "Accuracy")
        elif "disc_loss" in history:
            ax5 = fig.add_subplot(gs[1, 1])
            ax5.plot(E, H["disc_loss"], color=PURPLE, lw=2, label="Discriminator")
            ax5.axhline(0.693, color="gray", ls=":", alpha=0.6, label="Nash eq. (ln2)")
            styled_ax(ax5, "5. Discriminator Loss", "Loss")

        ax6 = fig.add_subplot(gs[1, 2])
        milestones = sorted(set(max(1, min(m, len(epochs))) for m in [
            1, len(epochs)//4, len(epochs)//2, 3*len(epochs)//4, best_ep, len(epochs)
        ]))
        bers_at = [history["val_ber"][m-1] for m in milestones if m <= upto]
        bar_clr = [RED if b > 0.2 else AMBER if b > 0.1 else GREEN for b in bers_at]
        bars    = ax6.bar([str(m) for m in milestones if m <= upto], bers_at, color=bar_clr, edgecolor="white")
        ax6.axhline(0.05, color="gray", ls=":", alpha=0.7, label="5% target")
        ax6.set_xlabel("Epoch"); ax6.set_ylabel("Val BER")
        ax6.set_title("6. Val BER at Key Epochs", fontsize=11, fontweight="bold")
        ax6.set_facecolor(CHART_BG); ax6.grid(True, ls="--", alpha=0.4, axis="y"); ax6.legend(fontsize=8)
        for bar, v in zip(bars, bers_at):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                     f"{v:.3f}", ha="center", fontsize=8)
        n_ep = len(epochs)
        for ax_ in (ax1, ax2, ax3 if "val_snr" in history else None, ax4 if "loss_recon" in history else None,
                    ax5 if ("val_presence_acc" in history or "disc_loss" in history) else None):
            if ax_ is not None:
                ax_.set_xlim(0.7, n_ep + 0.3)
        ax1.set_ylim(0, max(max(history["train_loss"]), max(history["val_loss"])) * 1.08)
        ax2.set_ylim(0, max(max(history["train_ber"]), max(history["val_ber"])) * 1.08)
        ax6.set_ylim(0, max(history["val_ber"]) * 1.2)
        return fig

    import time as _time
    n_ep = len(epochs)
    cp, cs = st.columns([1, 3])
    play = cp.button("▶️ Play training", use_container_width=True,
                     help="Replays the training one epoch at a time. It only draws saved numbers, nothing is trained.")
    ep_show = cs.slider("Epoch shown (drag to move through the training)", 1, n_ep, n_ep, key="tm_epoch")
    plot_slot = st.empty()
    if play:
        for e in range(1, n_ep + 1):
            f_ = draw_training(e)
            plot_slot.pyplot(f_, use_container_width=True)
            plt.close(f_)
            _time.sleep(0.35)
    else:
        f_ = draw_training(ep_show)
        plot_slot.pyplot(f_, use_container_width=True)
        plt.close(f_)

    with st.expander("📋 Raw Training Data"):
        import pandas as pd
        df = pd.DataFrame({
            "Epoch":       epochs,
            "Train Loss":  history["train_loss"],
            "Val Loss":    history["val_loss"],
            "Train BER":   history["train_ber"],
            "Val BER":     history["val_ber"],
        })
        if "val_snr" in history:
            df["Val SNR (dB)"] = history["val_snr"]
        st.dataframe(df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# ROBUSTNESS TEST  (now with 8 attacks)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚔️ Robustness Test":
    page_hero("⚔️", "Robustness Testing", "Attack the audio and see whether the watermark survives.")
    st.caption("Apply real-world style edits (noise, filtering, compression, echo, speed and pitch changes) "
               "and see whether the watermark survives.")

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running `train_v3.py`.")
        st.stop()
    st.info("Upload a file and click **Run Robustness Test**. Your file is attacked exactly as it is and the detector "
            "reports whether its watermark survives each attack. A clean file should show no watermark under every attack.")
    if PROTECTED:
        st.info("🛡️ The attacks use the standard mode. Turn protected mode off in the sidebar to test standard files.")
    check_mode = True

    col_up, col_cfg = st.columns([2, 1])
    with col_up:
        uploaded_r = st.file_uploader("Upload Audio File", type=AUDIO_TYPES, key="robust_upload")
    with col_cfg:
        st.caption("No ID to type: the file's own Owner ID is read first and then attacked.")
        owner_id_r = None
        attacks_sel = st.multiselect("Attacks to test", AttackLayer.ATTACKS,
                                     default=AttackLayer.ATTACKS, key="rob_attacks")
        hamming_thr_r = st.slider("Hamming Threshold", 0, cfg.NUM_BITS, 0, key="rob_thr",
                                  help="Max bit errors allowed to confirm ownership (0 = exact ID match)")

    if uploaded_r and attacks_sel:
        st.audio(uploaded_r, format=uploaded_r.type or "audio/wav")
        if st.button("⚔️ Run Robustness Test", type="primary", use_container_width=True):
            with tempfile.NamedTemporaryFile(suffix=upload_suffix(uploaded_r), delete=False) as tmp:
                tmp.write(uploaded_r.getvalue())
                tmp_path = tmp.name
            try:
                import pandas as pd
                if check_mode:
                    pre_det = system.detect(tmp_path, speed_search=False)
                    owner_id_r = pre_det["owner_id"] if pre_det.get("owner_id") is not None else 0
                    if pre_det.get("owner_id") is not None:
                        st.caption(f"Owner ID read from your file: {owner_id_r}")
                    else:
                        st.caption("No watermark was found in your file before the attacks, so it should stay clean under every attack.")

                if True:   # your own file is always attacked first, exactly as it is
                    with st.spinner("Attacking the file and running the detector..."):
                        results = system.attack_and_detect(tmp_path, int(owner_id_r), attacks_sel,
                                                           hamming_threshold=hamming_thr_r)
                    if not results:
                        st.error("Audio too short — need at least 1 second of audio.")
                        st.stop()

                    n_total = len(results)
                    n_found = sum(r["watermark_found"] for r in results.values())
                    n_ver   = sum(r["ownership_verified"] for r in results.values())
                    ids     = sorted({r["owner_id_detected"] for r in results.values()
                                      if r["owner_id_detected"] is not None})

                    if n_found == 0:
                        st.info(f"🔎 No watermark found under any of the {n_total} attacks. This file looks clean.")
                    elif n_ver == n_total:
                        st.success(f"✅ Ownership by ID {int(owner_id_r)} verified under all {n_total} attacks.")
                    elif n_ver == 0:
                        st.error(f"❌ Watermark found under {n_found}/{n_total} attacks, but it does not belong "
                                 f"to ID {int(owner_id_r)}. Detected ID(s): {', '.join(map(str, ids))}.")
                    else:
                        st.warning(f"⚠️ Watermark found under {n_found}/{n_total} attacks. Ownership by "
                                   f"ID {int(owner_id_r)} verified under {n_ver}/{n_total}.")

                    rows = []
                    for atk, r in results.items():
                        if not r["watermark_found"]:
                            verdict = "No watermark"
                        elif r["ownership_verified"]:
                            verdict = "✅ Verified"
                        else:
                            verdict = "❌ Different owner"
                        rows.append({
                            "Attack": atk,
                            "Presence score": round(r["presence"], 3),
                            "Watermark found": "Yes" if r["watermark_found"] else "No",
                            "Detected ID": str(r["owner_id_detected"]) if r["owner_id_detected"] is not None else "—",
                            "Bit errors vs claimed ID": str(r["hamming_dist"]) if r["hamming_dist"] is not None else "—",
                            "Result": verdict,
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                    names = list(results.keys())
                    pres  = [results[a]["presence"] for a in names]
                    colors = [GREEN if results[a]["ownership_verified"]
                              else AMBER if results[a]["watermark_found"]
                              else GREY for a in names]
                    marks = ["✓" if results[a]["ownership_verified"] else "≠" if results[a]["watermark_found"]
                             else "–" for a in names]
                    fig, ax = plt.subplots(figsize=(10, max(3, len(names) * 0.55)))
                    ax.barh(names, pres, color=colors, edgecolor="white", height=0.5)
                    for y, (p, m) in enumerate(zip(pres, marks)):
                        ax.text(min(p, 0.93) + 0.02, y, m, va="center", fontsize=11, fontweight="bold")
                    ax.axvline(0.5, color=NAVY, ls="--", lw=1.5, label="Detection threshold (0.5)")
                    ax.set_xlim(0, 1)
                    ax.set_xlabel("Presence score (0 = clean, 1 = watermarked)")
                    ax.set_title("Watermark presence after each attack "
                                 "(✓ green = verified, ≠ amber = other owner, – grey = none)",
                                 fontsize=11, fontweight="bold")
                    ax.set_facecolor(CHART_BG); ax.legend(fontsize=9)
                    ax.grid(True, ls="--", alpha=0.4, axis="x")
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                st.caption(
                    "Known limitation: this page applies time_stretch and pitch_shift separately to each "
                    "1-second segment, which breaks the timing the decoder relies on, so the watermark is lost "
                    "under those two. The Detect page undoes a speed change of the whole file (up to about ±15%), "
                    "but not a tempo-only or pitch-only change."
                )

            except Exception as e:
                st.error(f"Robustness test error: {e}")
            finally:
                os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — SPECTROGRAM ANALYSIS  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Spectrogram Analysis":
    page_hero("🔬", "Spectrogram Analysis", "See where the watermark sits in frequency and time.")
    st.caption(
        "Look at your audio file in frequency and time: see whether it carries a watermark, "
        "where a visible picture or text sits, and how strongly each Owner ID bit is present."
    )

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running `train_v3.py`.")
        st.stop()

    st.info(
        "**How to use this page:** upload an audio file and click Analyse. Your file is read exactly as it is "
        "(nothing is added): you see its spectrogram, a zoom on the high band where a visible picture sits, "
        "a presence score for every second, and the Owner ID bits if a watermark is found."
    )

    col_up, col_id = st.columns([2, 1])
    with col_up:
        spec_file = st.file_uploader("Upload Audio File", type=AUDIO_TYPES, key="spec_upload")
    with col_id:
        analysis_mode = st.selectbox(
            "Analysis mode",
            ["STFT Spectrogram (linear frequency)", "Mel Spectrogram (64 mel bins)"],
            help="Use the STFT (linear frequency) view to see a visible picture or text. "
                 "The mel view squeezes the high frequencies, where the picture sits.",
        )

    if spec_file:
        st.audio(spec_file, format=spec_file.type or "audio/wav")

        if st.button("🔬 Analyse Spectrogram", type="primary", use_container_width=True):
            with tempfile.NamedTemporaryFile(suffix=upload_suffix(spec_file), delete=False) as tmp:
                tmp.write(spec_file.getvalue())
                tmp_path = tmp.name
            try:
                if True:   # your own file is always read first, exactly as it is
                    with st.spinner("Reading the file with the detector..."):
                        wav_a = system._load_wav(tmp_path)
                        p_a, c_a = detector_view(system, wav_a)
                    if not p_a:
                        st.error("The audio is too short (at least 1 second is needed).")
                        st.stop()
                    mean_p = float(np.mean(p_a))
                    if mean_p >= 0.5:
                        verdict_card("warn", "This file carries a watermark",
                                     f"Mean presence score {mean_p:.2f}. The carrier bars below show its Owner ID bits.")
                    else:
                        verdict_card("ok", "No watermark found in this file",
                                     f"Mean presence score {mean_p:.2f}, below the 0.5 threshold. Nothing is added or shown in red.")
                    fig_s, ax1 = plt.subplots(figsize=(15, 4.8))   # the spectrogram gets its own full-width plot
                    dur_a = wav_a.shape[-1] / cfg.SAMPLE_RATE
                    if "Mel" in analysis_mode:
                        S_a = compute_mel_spectrogram(wav_a.squeeze(), cfg.SAMPLE_RATE)
                        vmax_a = float(S_a.max())
                        imA = ax1.imshow(S_a, aspect="auto", origin="lower", cmap="magma", vmin=vmax_a - 80, vmax=vmax_a,
                                         extent=[0, dur_a, 0, S_a.shape[0]])
                        ax1.set_title("Your file (mel spectrogram)", fontsize=11)
                        ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Mel bin (low → high)")
                    else:
                        S_lin = torch.stft(wav_a.detach().float().reshape(-1), 512, 128, window=torch.hann_window(512),
                                           return_complex=True).abs().numpy()
                        S_lin = 20 * np.log10(S_lin + 1e-6)
                        vmax_a = float(S_lin.max())
                        imA = ax1.imshow(S_lin, aspect="auto", origin="lower", cmap="magma", vmin=vmax_a - 80, vmax=vmax_a,
                                         extent=[0, dur_a, 0, cfg.SAMPLE_RATE / 2])
                        ax1.set_title("Your file (spectrogram)", fontsize=11)
                        ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Frequency (Hz)")
                    plt.colorbar(imA, ax=ax1, label="dB")
                    plt.tight_layout()
                    st.pyplot(fig_s, use_container_width=True)
                    plt.close(fig_s)
                    if "Mel" not in analysis_mode:
                        # zoom on the high band where a visible picture or text sits, with its own contrast
                        f_lo, f_hi = 3500, 8000
                        b_lo, b_hi = int(f_lo / (cfg.SAMPLE_RATE / 2) * (S_lin.shape[0] - 1)), S_lin.shape[0]
                        Sz = S_lin[b_lo:b_hi]
                        vz = float(np.percentile(Sz, 99.5))
                        fig_z, az = plt.subplots(figsize=(15, 3.6))
                        imZ = az.imshow(Sz, aspect="auto", origin="lower", cmap="magma", vmin=vz - 45, vmax=vz,
                                        extent=[0, dur_a, f_lo, f_hi])
                        az.set_title("Zoom: 3,500 to 8,000 Hz (where a visible picture or text sits)", fontsize=11)
                        az.set_xlabel("Time (s)"); az.set_ylabel("Frequency (Hz)")
                        plt.colorbar(imZ, ax=az, label="dB")
                        plt.tight_layout()
                        st.pyplot(fig_z, use_container_width=True)
                        plt.close(fig_z)
                    fig_a, (ax2, ax3) = plt.subplots(1, 2, figsize=(15, 3.4))
                    ax2.plot(np.arange(1, len(p_a) + 1), p_a, color=BLUE, lw=2, marker="o", ms=3)
                    ax2.axhline(0.5, color=NAVY, ls="--", lw=1.5, label="Detection threshold (0.5)")
                    ax2.set_ylim(-0.05, 1.05); ax2.set_xlabel("Second of the song"); ax2.set_ylabel("Presence score")
                    ax2.set_title("Presence score in every second", fontsize=11)
                    ax2.set_facecolor(CHART_BG); ax2.grid(True, ls="--", alpha=0.4); ax2.legend(fontsize=8)
                    ax3.bar(np.arange(1, len(c_a) + 1), c_a, color=BLUE)
                    ax3.axhline(0, color="black", lw=0.8)
                    ax3.set_xticks(np.arange(1, len(c_a) + 1)); ax3.set_xlabel("Carrier number (one per Owner ID bit)")
                    ax3.set_ylabel("Correlation with the carrier"); ax3.set_title("Match with each secret-key carrier", fontsize=11)
                    ax3.set_ylim(-10, 10)   # same scale as a watermarked file, so tiny bars look tiny
                    ax3.set_facecolor(CHART_BG); ax3.grid(True, ls="--", alpha=0.4, axis="y")
                    plt.tight_layout()
                    st.pyplot(fig_a, use_container_width=True)
                    plt.close(fig_a)
                    st.caption("📌 A clean file stays near 0 with small, random bars. A watermarked file stays near 1 with large "
                               "bars. A visible picture or text (made on the Embed page) shows in the top plot, inside its "
                               "frequency band (4,200 to 7,600 Hz by default), best in the STFT view.")

            except Exception as e:
                st.error(f"Spectrogram analysis error: {e}")
            finally:
                os.unlink(tmp_path)
