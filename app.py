"""
app.py - BridgeMind v3
Complete application:
  - Multi-entry per day
  - Rich multi-turn AI conversation
  - Quick mood updates between check-ins
  - Full dashboard with trend analysis
  - Peer matching with full invitation workflow (send / receive / accept / decline)
  - Zero emoji/icon usage in UI
"""
import json, re, random, html
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime, date, timedelta
from pathlib import Path

from database import (
    init_db, create_user, get_user, get_user_by_id, user_exists,
    save_daily_log, get_user_logs, get_today_logs,
    get_today_entry_count, get_streak, get_weekly_avg,
    save_mood_update, get_mood_updates,
    save_message, get_conversation, get_last_n_messages, clear_conversation,
    # invitation system
    send_invitation, get_pending_invitations, get_sent_invitations,
    respond_invitation, get_accepted_connections, count_pending_invitations,
    # peer messaging
    send_peer_message, get_peer_conversation, count_unread_peer_messages,
    count_unread_from, get_last_peer_message,
)
from ai_engine import analyze, generate_reply, standalone_reply, is_crisis, RECS, ACTIVITIES, ACTIVITY_CATEGORIES, get_activities
from matching import find_matches, ALL_INTERESTS

# ── Config ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="BridgeMind", page_icon="B", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&family=Playfair+Display:ital,wght@0,400;0,600;1,400&display=swap');

:root {
  --bg:      #070714;
  --bg1:     #0c0c22;
  --bg2:     #10102a;
  --glass:   rgba(255,255,255,0.042);
  --border:  rgba(255,255,255,0.08);
  --border2: rgba(255,255,255,0.13);
  --v:       #8875ff;
  --b:       #3d9eff;
  --g:       #2dd4a0;
  --y:       #f5c842;
  --r:       #ff6b6b;
  --pk:      #ff7eb3;
  --text:    #e2ddf5;
  --muted:   rgba(226,221,245,0.42);
  --muted2:  rgba(226,221,245,0.22);
}

html,body,[class*="css"] {
  font-family:'DM Sans',sans-serif !important;
  background:var(--bg) !important;
  color:var(--text) !important;
}

.stApp::before {
  content:''; position:fixed; top:-40vh; left:-30vw;
  width:90vw; height:90vh;
  background:radial-gradient(ellipse,rgba(136,117,255,.09) 0%,transparent 68%);
  pointer-events:none; z-index:0;
}

.panel {
  background:var(--glass);
  backdrop-filter:blur(28px);
  border:1px solid var(--border);
  border-radius:18px;
  padding:26px 30px;
  margin-bottom:16px;
  position:relative; z-index:1;
}
.panel-sm {
  background:var(--glass);
  border:1px solid var(--border);
  border-radius:12px;
  padding:14px 18px;
  margin-bottom:10px;
}
.panel-accent {
  background:linear-gradient(135deg,rgba(136,117,255,.14),rgba(61,158,255,.09));
  border:1px solid rgba(136,117,255,.22);
  border-radius:18px;
  padding:30px 36px;
  margin-bottom:20px;
}

.orb {
  width:58px; height:58px; border-radius:50%; flex-shrink:0;
  background:conic-gradient(from 180deg,var(--v),var(--b),var(--pk),var(--v));
  box-shadow:0 0 38px rgba(136,117,255,.45);
  animation:spin-orb 8s linear infinite, pulse-orb 3s ease-in-out infinite;
}
@keyframes spin-orb  { to { filter:hue-rotate(360deg); } }
@keyframes pulse-orb {
  0%,100% { box-shadow:0 0 38px rgba(136,117,255,.45); }
  50%      { box-shadow:0 0 60px rgba(136,117,255,.7); }
}

.metric {
  background:var(--glass); border:1px solid var(--border);
  border-radius:14px; padding:18px 14px; text-align:center;
}
.metric-val {
  font-family:'Playfair Display',serif;
  font-size:32px; font-weight:600; line-height:1; letter-spacing:-1px;
}
.metric-lbl {
  font-size:9.5px; color:var(--muted); text-transform:uppercase;
  letter-spacing:1.8px; margin-top:6px;
}

.badge {
  display:inline-block; border-radius:30px;
  padding:4px 15px; font-size:11px; font-weight:600; letter-spacing:.6px;
}
.s { background:rgba(45,212,160,.12); color:var(--g); border:1px solid rgba(45,212,160,.28); }
.w { background:rgba(245,200,66,.1);  color:var(--y); border:1px solid rgba(245,200,66,.28); }
.d { background:rgba(255,107,107,.1); color:var(--r); border:1px solid rgba(255,107,107,.28); }

.pg-wrap { background:rgba(255,255,255,.07); border-radius:5px; height:7px; overflow:hidden; margin:4px 0; }
.pg-fill  { height:100%; border-radius:5px; transition:width .6s ease; }

.chat-scroll {
  max-height:440px; overflow-y:auto; padding:2px 0;
}
.chat-scroll::-webkit-scrollbar { width:3px; }
.chat-scroll::-webkit-scrollbar-thumb { background:rgba(136,117,255,.25); border-radius:3px; }

.bubble-user {
  background:rgba(136,117,255,.14);
  border:1px solid rgba(136,117,255,.2);
  border-radius:18px 18px 4px 18px;
  padding:13px 17px; margin:9px 0; margin-left:16%;
  font-size:13.5px; line-height:1.65; color:rgba(226,221,245,.9);
}
.bubble-ai {
  background:rgba(255,255,255,.038);
  border:1px solid var(--border);
  border-radius:18px 18px 18px 4px;
  padding:15px 19px; margin:9px 0; margin-right:16%;
  font-size:13.5px; line-height:1.75; color:var(--text);
}
.speaker {
  font-size:9px; font-weight:600; letter-spacing:1.8px;
  text-transform:uppercase; margin-bottom:6px;
}
.sp-ai   { color:var(--v); }
.sp-user { color:var(--muted); text-align:right; }

.crisis {
  background:rgba(255,107,107,.09);
  border:1px solid rgba(255,107,107,.35);
  border-radius:14px; padding:20px 24px; margin:12px 0;
}

.rec {
  background:rgba(136,117,255,.07);
  border:1px solid rgba(136,117,255,.16);
  border-radius:11px; padding:12px 16px; margin-bottom:9px;
  font-size:13.5px; line-height:1.65;
}

.tag {
  display:inline-block;
  background:rgba(61,158,255,.1); color:var(--b);
  border:1px solid rgba(61,158,255,.2);
  border-radius:20px; padding:3px 12px; font-size:11px; margin:2px;
}

.div { height:1px; background:linear-gradient(90deg,transparent,var(--border),transparent); margin:18px 0; }

.chip {
  display:inline-block;
  background:rgba(255,255,255,.05); border:1px solid var(--border);
  border-radius:20px; padding:3px 12px; font-size:11px;
  color:var(--muted); margin:2px;
}

.match {
  background:rgba(61,158,255,.06);
  border:1px solid rgba(61,158,255,.16);
  border-radius:16px; padding:20px; margin-bottom:12px;
}

.inv-card {
  background:rgba(136,117,255,.07);
  border:1px solid rgba(136,117,255,.2);
  border-radius:16px; padding:20px; margin-bottom:12px;
}

.inv-accepted {
  background:rgba(45,212,160,.06);
  border:1px solid rgba(45,212,160,.2);
  border-radius:16px; padding:20px; margin-bottom:12px;
}

/* Peer chat */
.peer-chat-scroll {
  max-height:420px; overflow-y:auto; padding:4px 0;
  display:flex; flex-direction:column;
}
.peer-chat-scroll::-webkit-scrollbar { width:3px; }
.peer-chat-scroll::-webkit-scrollbar-thumb { background:rgba(45,212,160,.2); border-radius:3px; }

.p-bubble-me {
  background:rgba(136,117,255,.18);
  border:1px solid rgba(136,117,255,.25);
  border-radius:18px 18px 4px 18px;
  padding:11px 16px; margin:7px 0; margin-left:18%;
  font-size:13.5px; line-height:1.65; align-self:flex-end;
  max-width:80%;
}
.p-bubble-them {
  background:rgba(45,212,160,.07);
  border:1px solid rgba(45,212,160,.18);
  border-radius:18px 18px 18px 4px;
  padding:11px 16px; margin:7px 0; margin-right:18%;
  font-size:13.5px; line-height:1.65; align-self:flex-start;
  max-width:80%;
}
.p-time {
  font-size:9.5px; color:var(--muted2); margin-top:4px;
}
.unread-dot {
  display:inline-block; width:8px; height:8px;
  background:#ff6b6b; border-radius:50%; margin-left:6px;
  vertical-align:middle;
}

/* Activity cards */
.activity-card {
  border-radius:16px;
  padding:20px 22px;
  margin-bottom:12px;
  position:relative;
  transition:transform .2s;
}
.activity-card:hover { transform:translateY(-2px); }
.activity-header {
  display:flex; align-items:center; gap:12px; margin-bottom:10px;
}
.activity-cat {
  display:inline-block; border-radius:20px;
  padding:3px 11px; font-size:10px; font-weight:700;
  letter-spacing:.8px; text-transform:uppercase;
}
.activity-name {
  font-size:15px; font-weight:600; line-height:1.3;
  margin-bottom:6px;
}
.activity-desc {
  font-size:13px; line-height:1.7;
  color:rgba(226,221,245,.78);
  margin-bottom:10px;
}
.activity-why {
  font-size:11.5px; color:var(--muted);
  line-height:1.6; font-style:italic;
  border-left:2px solid rgba(255,255,255,.1);
  padding-left:10px;
}
.activity-duration {
  font-size:11px; font-weight:600;
  letter-spacing:.5px; opacity:.7;
}

.notif-badge {
  display:inline-block;
  background:#ff6b6b; color:white;
  border-radius:50%; width:18px; height:18px;
  font-size:10px; font-weight:700; text-align:center; line-height:18px;
  margin-left:6px;
}

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
  background:rgba(255,255,255,.04) !important;
  border:1px solid var(--border) !important;
  border-radius:11px !important;
  color:var(--text) !important;
  font-family:'DM Sans',sans-serif !important;
  font-size:13.5px !important;
}
div[data-testid="stSelectbox"]>div,
div[data-testid="stMultiSelect"]>div {
  background:rgba(255,255,255,.04) !important;
  border:1px solid var(--border) !important;
  border-radius:11px !important;
}
div[data-testid="stButton"] button {
  background:linear-gradient(135deg,var(--v),var(--b)) !important;
  color:white !important; border:none !important;
  border-radius:30px !important;
  font-family:'DM Sans',sans-serif !important;
  font-weight:600 !important; font-size:13.5px !important;
  padding:9px 24px !important;
  box-shadow:0 3px 18px rgba(136,117,255,.28) !important;
  transition:all .2s !important;
}
div[data-testid="stButton"] button:hover {
  transform:translateY(-2px) !important;
  box-shadow:0 7px 26px rgba(136,117,255,.48) !important;
}
.stSlider>div>div>div { background:var(--v) !important; }
.stTabs [data-baseweb="tab"] {
  color:var(--muted) !important;
  font-family:'DM Sans',sans-serif !important; font-size:13px !important;
}
.stTabs [aria-selected="true"] { color:var(--v) !important; border-bottom-color:var(--v) !important; }
section[data-testid="stSidebar"] {
  background:var(--bg1) !important; border-right:1px solid var(--border) !important;
}
footer,#MainMenu { visibility:hidden; }
::-webkit-scrollbar { width:4px; height:4px; }
::-webkit-scrollbar-thumb { background:rgba(136,117,255,.25); border-radius:4px; }
</style>
""", unsafe_allow_html=True)

# ── Init ───────────────────────────────────────────────────────────────────────
init_db()

def ss(k, v=None):
    if k not in st.session_state: st.session_state[k] = v

ss("user"); ss("page", "login")
ss("log_id"); ss("status", "watch")
ss("turn", 0); ss("analyzed", False)
ss("active_peer_chat", None)   # user_id of the person we're chatting with

# ── Helpers ────────────────────────────────────────────────────────────────────
def pg(val, mx=10, color="#8875ff"):
    pct = int(val/mx*100)
    return f'<div class="pg-wrap"><div class="pg-fill" style="width:{pct}%;background:{color};"></div></div>'

def bdg(s):
    m = {"stable":"s","watch":"w","distress":"d"}
    l = {"stable":"Stable","watch":"Watch","distress":"Distress"}
    css = m.get(s, "w"); lbl = l.get(s, s)
    return '<span class="badge ' + css + '">' + lbl + '</span>'

def sc(s):
    return {"stable":"#2dd4a0","watch":"#f5c842","distress":"#ff6b6b"}.get(s,"#8875ff")

def safe(text):
    """Escape user-supplied text before injecting into HTML."""
    return html.escape(str(text))

MOOD_LIST = ["Anxious","Lonely","Tired","Sad","Okay","Calm","Motivated","Happy",
             "Stressed","Numb","Overwhelmed","Hopeful","Disconnected","Grateful","Irritable","Uncertain"]

# ══════════════════════════════════════════════════════════════════════════════
# LOGIN
# ══════════════════════════════════════════════════════════════════════════════
def page_login():
    st.markdown("""
    <div class="panel-accent">
      <div style="display:flex;align-items:center;gap:20px;margin-bottom:16px;">
        <div class="orb"></div>
        <div>
          <h1 style="font-family:'Playfair Display',serif;font-size:38px;margin:0;
                     letter-spacing:-1.5px;
                     background:linear-gradient(135deg,#b8acff,#7ecfff);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            BridgeMind
          </h1>
          <p style="margin:4px 0 0;color:var(--muted);font-size:14px;font-weight:300;font-style:italic;">
            Daily emotional intelligence companion
          </p>
        </div>
      </div>
      <p style="color:var(--muted);font-size:13px;line-height:1.75;max-width:500px;margin:0;">
        BridgeMind listens deeply, learns your patterns, and connects you with people who understand.
        Check in every day, talk to the AI anytime, and never feel alone in what you are going through.
      </p>
    </div>
    """, unsafe_allow_html=True)

    t1, t2 = st.tabs(["Sign in", "Create account"])

    with t1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Welcome back")
        u = st.text_input("Username", key="li_u", placeholder="your username")
        if st.button("Sign in", key="btn_li"):
            if u.strip():
                user = get_user(u.strip())
                if user:
                    st.session_state.user     = user
                    st.session_state.page     = "daily"
                    clear_conversation(user["id"])
                    st.session_state.turn     = 0
                    st.session_state.analyzed = False
                    st.rerun()
                else:
                    st.error("Username not found.")
        st.markdown('</div>', unsafe_allow_html=True)

    with t2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Tell us about yourself")
        st.caption("Everything stays private and stored only on your device.")
        c1, c2 = st.columns(2)
        with c1:
            nu  = st.text_input("Choose a username", placeholder="e.g. alex_b")
            age = st.number_input("Age", 13, 100, 25)
        with c2:
            gnd = st.selectbox("Gender (optional)", ["Prefer not to say","Female","Male","Non-binary","Other"])
            sit = st.selectbox("Living situation", ["Living alone","With partner","With family","Housemates","Other"])
        st.markdown('<div class="div"></div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Usual loneliness level**")
            lon = st.slider("", 1, 10, 5, key="r_lon")
            st.markdown(pg(lon), unsafe_allow_html=True)
        with c4:
            st.markdown("**Usual stress level**")
            str_ = st.slider("", 1, 10, 4, key="r_str")
            st.markdown(pg(str_, color="#f5c842"), unsafe_allow_html=True)
        freq = st.selectbox("How often do you socialize?", ["rarely","sometimes","often","every day"])
        ints = st.multiselect("Your interests (up to 6)", ALL_INTERESTS, max_selections=6)
        if st.button("Create account", key="btn_reg"):
            if not nu.strip():
                st.error("Username is required.")
            elif user_exists(nu.strip()):
                st.error("Username already taken.")
            else:
                g   = None if gnd == "Prefer not to say" else gnd
                uid = create_user(nu.strip(), age, g, sit, lon, str_, freq, ints)
                if uid:
                    st.session_state.user     = get_user(nu.strip())
                    st.session_state.page     = "daily"
                    st.session_state.analyzed = False
                    st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DAILY CHECK-IN + AI CONVERSATION
# ══════════════════════════════════════════════════════════════════════════════
def page_daily():
    user    = st.session_state.user
    today   = date.today().strftime("%d %B %Y")
    streak  = get_streak(user["id"])
    entries = get_today_entry_count(user["id"])
    t_logs  = get_today_logs(user["id"])
    updates = get_mood_updates(user["id"], limit=8)

    st.markdown(f"""
    <div class="panel-accent" style="padding:22px 28px;">
      <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;">
        <div class="orb" style="width:48px;height:48px;"></div>
        <div style="flex:1;">
          <div style="font-size:19px;font-weight:600;">Hello, {safe(user['username'])}</div>
          <div style="font-size:12px;color:var(--muted);margin-top:2px;">{today}</div>
        </div>
        <div style="text-align:center;min-width:64px;">
          <div style="font-family:'Playfair Display',serif;font-size:28px;color:var(--v);">{streak}</div>
          <div style="font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px;">streak</div>
        </div>
        <div style="text-align:center;min-width:64px;">
          <div style="font-family:'Playfair Display',serif;font-size:28px;color:var(--b);">{entries}</div>
          <div style="font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px;">today</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if t_logs or updates:
        st.markdown('<div class="panel-sm">', unsafe_allow_html=True)
        st.markdown("<span style='font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:1.5px;'>Today's activity</span>", unsafe_allow_html=True)
        st.markdown("<div style='margin-top:8px;'>", unsafe_allow_html=True)
        for lg in t_logs:
            ts = lg["timestamp"][11:16] if lg["timestamp"] else ""
            st.markdown(
                f'<span class="chip">{ts} · Check-in {lg["entry_num"]}</span> '
                f'{bdg(lg["status"])} '
                f'<span style="font-size:11px;color:var(--muted);"> E:{lg["energy"]} I:{lg["isolation"]} A:{lg["anxiety"]}</span>',
                unsafe_allow_html=True)
        for upd in updates[:4]:
            ts = upd["timestamp"][11:16] if upd["timestamp"] else ""
            st.markdown(
                f'<span class="chip">{ts} · Quick update</span> '
                f'<span class="tag">{safe(upd["mood"])}</span> '
                f'<span style="font-size:11px;color:var(--muted);">{safe(upd["note"][:50])}</span>',
                unsafe_allow_html=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

    tab_checkin, tab_chat, tab_update = st.tabs([
        "Full check-in", "Talk to BridgeMind", "Quick mood update"
    ])

    # ── TAB 1 ──────────────────────────────────────────────────
    with tab_checkin:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### How are you feeling right now?")
        st.caption("You can check in multiple times a day — each entry is tracked separately.")

        free = st.text_area("Describe your emotional state freely",
            placeholder="Write without filtering. What is going through your mind?",
            height=140, key="ft")
        mood_sel = st.multiselect("Mood tags (optional, up to 3)", MOOD_LIST, max_selections=3, key="mt")

        st.markdown('<div class="div"></div>', unsafe_allow_html=True)
        st.markdown("**Rate these three dimensions:**")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Energy**")
            en = st.slider("", 1, 10, 5, key="se")
            ec = "#2dd4a0" if en>=7 else "#f5c842" if en>=4 else "#ff6b6b"
            st.markdown(pg(en, color=ec), unsafe_allow_html=True)
            st.caption(f"{en} / 10")
        with c2:
            st.markdown("**Isolation**")
            iso = st.slider("", 1, 10, 5, key="si")
            ic  = "#2dd4a0" if iso<=3 else "#f5c842" if iso<=6 else "#ff6b6b"
            st.markdown(pg(iso, color=ic), unsafe_allow_html=True)
            st.caption(f"{iso} / 10")
        with c3:
            st.markdown("**Anxiety**")
            anx = st.slider("", 1, 10, 4, key="sa")
            ac  = "#2dd4a0" if anx<=3 else "#f5c842" if anx<=6 else "#ff6b6b"
            st.markdown(pg(anx, color=ac), unsafe_allow_html=True)
            st.caption(f"{anx} / 10")
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("Analyze and save this check-in", use_container_width=True, key="btn_ana"):
            if not free.strip():
                st.warning("Please write something before submitting.")
                return
            with st.spinner("Analyzing..."):
                result = analyze(free, en, iso, anx)
                tags   = ", ".join(mood_sel) if mood_sel else ""
                log_id, entry_num = save_daily_log(
                    user["id"], free, en, iso, anx, tags,
                    result["nlp_label"], result["nlp_confidence"]/100,
                    result["composite"], result["status"])
                st.session_state.log_id   = log_id
                st.session_state.status   = result["status"]
                st.session_state.turn     = 0
                st.session_state.analyzed = True
                save_message(user["id"], "user", free, log_id, "check-in")
                ai_reply = generate_reply(free, user, result["status"], 0, user["id"], log_id)

            st.markdown("---")
            st.markdown("#### Analysis")
            c_a, c_b, c_c, c_d = st.columns(4)
            for col, val, lbl, color in [
                (c_a, result["nlp_label"].upper(),       "NLP label",     "#8875ff"),
                (c_b, f"{result['nlp_confidence']}%",    "NLP confidence","#3d9eff"),
                (c_c, f"{int(result['composite']*100)}", "Composite",     "#f5c842"),
                (c_d, result["status"].upper(),          "Status",        sc(result["status"])),
            ]:
                col.markdown(f"""<div class="metric">
                  <div class="metric-val" style="color:{color};font-size:19px;">{val}</div>
                  <div class="metric-lbl">{lbl}</div></div>""", unsafe_allow_html=True)

            st.markdown(f"<br>{bdg(result['status'])}", unsafe_allow_html=True)

            if result["status"] == "distress":
                st.markdown("""<div class="crisis">
                  <div style="font-size:15px;font-weight:600;color:#ff6b6b;margin-bottom:8px;">
                    We are genuinely concerned about you right now
                  </div>
                  <p style="color:rgba(226,221,245,.8);margin:0;font-size:13.5px;line-height:1.75;">
                    What you are feeling is real and it matters deeply.<br>
                    France: 3114 &nbsp;|&nbsp; Belgium: 0800 32 123 &nbsp;|&nbsp; International: findahelpline.com
                  </p></div>""", unsafe_allow_html=True)

            # ── Activity suggestions ───────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
              <div style="font-size:17px;font-weight:600;">Suggested activities for right now</div>
              <div style="font-size:11px;color:var(--muted);padding:3px 12px;
                          background:rgba(255,255,255,.05);border-radius:20px;
                          border:1px solid var(--border);">Personalised to your state</div>
            </div>""", unsafe_allow_html=True)

            activities = get_activities(result["status"], en, iso, anx, n=3)

            for act in activities:
                cat    = act["category"]
                cfg    = ACTIVITY_CATEGORIES.get(cat, {"label": cat, "color": "#8875ff", "bg": "rgba(136,117,255,.1)"})
                color  = cfg["color"]
                bg     = cfg["bg"]
                border = color + "33"

                st.markdown(f"""
                <div class="activity-card" style="background:{bg};border:1px solid {border};">
                  <div class="activity-header">
                    <span class="activity-cat" style="background:{color}22;color:{color};border:1px solid {color}44;">
                      {cfg['label']}
                    </span>
                    <span class="activity-duration" style="color:{color};">
                      {act['duration']}
                    </span>
                  </div>
                  <div class="activity-name" style="color:{color};">{act['name']}</div>
                  <div class="activity-desc">{act['description']}</div>
                  <div class="activity-why">{act['why']}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**BridgeMind responded:**")
            with st.chat_message("assistant", avatar="🧠"):
                st.write(ai_reply)
            st.info("Continue the conversation in the **Talk to BridgeMind** tab")
            st.rerun()

    # ── TAB 2: AI CONVERSATION ─────────────────────────────────
    with tab_chat:
        st.markdown('<div class="panel" style="padding:22px 26px;">', unsafe_allow_html=True)
        st.markdown("#### Conversation with BridgeMind")
        st.caption("Private, ongoing conversation. BridgeMind listens, asks questions, and offers guidance.")

        convs = get_conversation(user["id"], limit=80)

        if not convs:
            st.markdown("""
            <div style="text-align:center;padding:44px 0;color:var(--muted);">
              <div style="font-family:'Playfair Display',serif;font-size:22px;margin-bottom:10px;">
                The conversation is empty
              </div>
              <p style="font-size:13px;">Complete a check-in to start, or just type something below.</p>
            </div>""", unsafe_allow_html=True)
        else:
            for msg in convs:
                if msg["role"] == "user":
                    with st.chat_message("user"):
                        st.write(msg["message"])
                else:
                    with st.chat_message("assistant", avatar="🧠"):
                        st.write(msg["message"])

        st.markdown('<div class="div"></div>', unsafe_allow_html=True)

        st.markdown("<span style='font-size:10px;color:var(--muted2);letter-spacing:1.5px;text-transform:uppercase;'>Quick prompts</span>", unsafe_allow_html=True)
        qp_cols = st.columns(3)
        for col, prompt in zip(qp_cols, [
            "I need help right now",
            "What can I do to feel better?",
            "I just need to talk",
        ]):
            if col.button(prompt, key=f"qp_{prompt[:8]}"):
                save_message(user["id"], "user", prompt, st.session_state.log_id)
                turn = st.session_state.turn + 1
                st.session_state.turn = turn
                if st.session_state.analyzed:
                    generate_reply(prompt, user, st.session_state.status, turn, user["id"], st.session_state.log_id)
                else:
                    standalone_reply(prompt, user, user["id"], turn)
                st.rerun()

        chat_msg = st.text_area("Your message",
            placeholder="Write what is on your mind...",
            height=95, key="chat_in", label_visibility="collapsed")

        col_send, col_clr = st.columns([3, 1])
        with col_send:
            send_btn = st.button("Send", use_container_width=True, key="btn_send")
        with col_clr:
            if st.button("Clear chat", use_container_width=True, key="btn_clr"):
                clear_conversation(user["id"])
                st.session_state.turn     = 0
                st.session_state.analyzed = False
                st.rerun()

        if send_btn and chat_msg.strip():
            save_message(user["id"], "user", chat_msg, st.session_state.log_id)
            turn = st.session_state.turn + 1
            st.session_state.turn = turn
            if st.session_state.analyzed:
                generate_reply(chat_msg, user, st.session_state.status, turn, user["id"], st.session_state.log_id)
            else:
                standalone_reply(chat_msg, user, user["id"], turn)
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 3: QUICK MOOD UPDATE ───────────────────────────────
    with tab_update:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Quick mood update")
        st.caption("No sliders — just a brief note about how you feel right now.")

        mood_choice = st.selectbox("Current mood", MOOD_LIST, key="qu_mood")
        note_text   = st.text_area("A quick note (optional)",
            placeholder="What is happening right now? One sentence is enough.",
            height=80, key="qu_note")

        if st.button("Save mood update", key="btn_qu"):
            note = note_text.strip() or mood_choice
            save_mood_update(user["id"], note, mood_choice, st.session_state.log_id)
            prompt = f"I am feeling {mood_choice.lower()} right now. {note}".strip()
            save_message(user["id"], "user", prompt, st.session_state.log_id, "mood_update")
            q_reply = standalone_reply(prompt, user, user["id"], st.session_state.turn + 1)
            st.session_state.turn += 1
            st.success("Mood update saved.")
            st.markdown(f"""<div class="bubble-ai" style="margin-top:12px;">
              <div class="speaker sp-ai">BridgeMind</div>
              {q_reply.replace(chr(10),'<br>')}
            </div>""", unsafe_allow_html=True)

        updates_list = get_mood_updates(user["id"], limit=6)
        if updates_list:
            st.markdown('<div class="div"></div>', unsafe_allow_html=True)
            st.markdown("**Recent updates**")
            for upd in updates_list:
                ts = upd["timestamp"][11:16] if upd["timestamp"] else ""
                st.markdown(
                    f'<span class="chip">{upd["timestamp"][:10]} {ts}</span> '
                    f'<span class="tag">{safe(upd["mood"])}</span> '
                    f'<span style="font-size:12.5px;color:var(--muted);margin-left:6px;">{safe(upd["note"][:80])}</span>',
                    unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard():
    user = st.session_state.user
    logs = get_user_logs(user["id"], limit=90)
    week = get_weekly_avg(user["id"])

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(f"#### {safe(user['username'])}'s emotional history")
    st.caption("Every check-in and mood update is tracked here.")
    st.markdown('</div>', unsafe_allow_html=True)

    if not logs:
        st.info("No data yet. Complete your first check-in.")
        if st.button("Go to check-in"):
            st.session_state.page = "daily"; st.rerun()
        return

    streak  = get_streak(user["id"])
    avg_e   = sum(l["energy"]    for l in logs) / len(logs)
    avg_i   = sum(l["isolation"] for l in logs) / len(logs)
    avg_a   = sum(l["anxiety"]   for l in logs) / len(logs)
    n_s     = sum(1 for l in logs if l["status"]=="stable")
    today_n = get_today_entry_count(user["id"])

    cols = st.columns(6)
    for col, val, lbl, color in [
        (cols[0], streak,               "Day streak",     "#8875ff"),
        (cols[1], f"{avg_e:.1f}",       "Avg energy",     "#2dd4a0"),
        (cols[2], f"{avg_i:.1f}",       "Avg isolation",  "#f5c842"),
        (cols[3], f"{avg_a:.1f}",       "Avg anxiety",    "#ff6b6b"),
        (cols[4], f"{n_s}/{len(logs)}", "Stable entries", "#3d9eff"),
        (cols[5], today_n,              "Today entries",  "#ff7eb3"),
    ]:
        col.markdown(f"""<div class="metric">
          <div class="metric-val" style="color:{color};">{val}</div>
          <div class="metric-lbl">{lbl}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    df  = pd.DataFrame(logs[::-1])
    df["ts"] = pd.to_datetime(df["timestamp"])
    bg, grid = "#070714", "#14142e"

    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    fig.patch.set_facecolor(bg)
    for ax in axes:
        ax.set_facecolor("#0c0c22"); ax.spines[:].set_color(grid)
        ax.tick_params(colors="#5050a0", labelsize=8); ax.grid(axis="y", color=grid, lw=0.5)

    axes[0].plot(range(len(df)), df["energy"],    color="#2dd4a0", lw=2, marker="o", ms=3.5, label="Energy")
    axes[0].plot(range(len(df)), df["isolation"], color="#f5c842", lw=2, marker="s", ms=3.5, label="Isolation")
    axes[0].plot(range(len(df)), df["anxiety"],   color="#ff6b6b", lw=2, marker="^", ms=3.5, label="Anxiety")
    axes[0].fill_between(range(len(df)), df["energy"], alpha=0.08, color="#2dd4a0")
    axes[0].set_ylim(0, 11); axes[0].set_ylabel("Score", color="#5050a0", fontsize=9)
    axes[0].set_title("Emotional scores per entry", color="#e2ddf5", fontsize=11, pad=8)
    axes[0].legend(facecolor="#0c0c22", labelcolor="#e2ddf5", edgecolor=grid, fontsize=8)

    axes[1].plot(range(len(df)), df["composite_score"]*100, color="#8875ff", lw=2.5)
    axes[1].fill_between(range(len(df)), df["composite_score"]*100, alpha=0.13, color="#8875ff")
    axes[1].axhline(35, color="#2dd4a0", ls="--", lw=1, alpha=0.5, label="Stable (<35)")
    axes[1].axhline(65, color="#ff6b6b", ls="--", lw=1, alpha=0.5, label="Distress (>65)")
    axes[1].set_ylim(0, 105); axes[1].set_ylabel("Risk %", color="#5050a0", fontsize=9)
    axes[1].set_title("Composite risk score per entry", color="#e2ddf5", fontsize=11, pad=8)
    axes[1].legend(facecolor="#0c0c22", labelcolor="#e2ddf5", edgecolor=grid, fontsize=8)

    s_colors = {"stable":"#2dd4a0","watch":"#f5c842","distress":"#ff6b6b"}
    for i, row in df.iterrows():
        axes[2].bar(i, 1, color=s_colors.get(row["status"],"#8875ff"), alpha=0.85, width=0.75)
    axes[2].set_yticks([]); axes[2].set_title("Status per entry", color="#e2ddf5", fontsize=11, pad=8)
    axes[2].legend(
        handles=[mpatches.Patch(color=v, label=k) for k, v in s_colors.items()],
        facecolor="#0c0c22", labelcolor="#e2ddf5", edgecolor=grid, fontsize=8)

    plt.tight_layout(pad=2.2)
    st.pyplot(fig); plt.close()

    if week:
        st.markdown("---"); st.markdown("**Daily averages (last 14 days)**")
        df_w = pd.DataFrame(week[::-1])[["log_date","e","i","a","cs","cnt"]].copy()
        df_w.columns = ["Date","Avg energy","Avg isolation","Avg anxiety","Avg risk","Entries"]
        st.dataframe(df_w.round(2), use_container_width=True, hide_index=True)

    st.markdown("---"); st.markdown("**Full entry log**")
    for log in logs[:20]:
        ts = log["timestamp"][11:16] if log["timestamp"] else ""
        st.markdown(f"""
        <div class="panel-sm" style="display:flex;gap:14px;align-items:flex-start;">
          <div style="min-width:110px;">
            <div style="font-size:11.5px;color:var(--v);font-weight:600;">{log['log_date']}</div>
            <div style="font-size:10px;color:var(--muted);">Entry {log['entry_num']} · {ts}</div>
          </div>
          <div style="flex:1;">
            <div style="margin-bottom:5px;">{bdg(log['status'])}</div>
            <div style="font-size:12.5px;color:var(--muted);line-height:1.55;">
              "{safe(log['free_text'][:100])}..."
            </div>
            <div style="font-size:11px;color:var(--muted2);margin-top:4px;">
              E:{log['energy']} · I:{log['isolation']} · A:{log['anxiety']}
              {'&nbsp;·&nbsp;' + safe(log['mood_tags']) if log.get('mood_tags') else ''}
            </div>
          </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MATCHING  (send invitations + manage inbox)
# ══════════════════════════════════════════════════════════════════════════════
def page_matching():
    user    = st.session_state.user
    user_id = user["id"]

    pending_count = count_pending_invitations(user_id)

    st.markdown(f"""<div class="panel">
      <h3 style="margin:0 0 6px;">Find a connection</h3>
      <p style="margin:0;color:var(--muted);font-size:13px;line-height:1.7;">
        BridgeMind compares emotional profiles using cosine similarity to find compatible people.
        All connections are fully anonymous until both parties agree to connect.
      </p>
    </div>""", unsafe_allow_html=True)

    tab_discover, tab_inbox, tab_sent, tab_connections = st.tabs([
        "Discover matches",
        f"Invitations received{'  (' + str(pending_count) + ')' if pending_count else ''}",
        "Invitations sent",
        "My connections",
    ])

    # ── TAB: Discover ──────────────────────────────────────────
    with tab_discover:
        with st.spinner("Comparing profiles..."):
            import time; time.sleep(0.3)
            matches = find_matches(user, top_n=5)

        if not matches:
            st.markdown("""<div class="panel" style="text-align:center;padding:48px;">
              <div style="font-family:'Playfair Display',serif;font-size:22px;color:var(--muted);margin-bottom:10px;">
                No matches yet
              </div>
              <p style="color:var(--muted);font-size:13px;">The community is still growing. Check back soon.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"**{len(matches)} compatible profile(s) found**")
            st.markdown("<br>", unsafe_allow_html=True)

            sent_ids = {s["receiver_id"] for s in get_sent_invitations(user_id)}
            conn_ids = {c["sender_id"] if c["sender_id"] != user_id else c["receiver_id"]
                        for c in get_accepted_connections(user_id)}

            for i, m in enumerate(matches):
                mu  = m["user"]
                pct = int(m["score"] * 100)
                try:
                    ints = json.loads(mu.get("interests") or "[]")
                except Exception:
                    ints = []
                tags = " ".join([f'<span class="tag">{safe(t)}</span>' for t in ints[:5]])
                other_id = mu["id"]

                st.markdown(f"""<div class="match">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:12px;">
                    <div style="display:flex;align-items:center;gap:14px;">
                      <div style="width:42px;height:42px;flex-shrink:0;
                                  background:conic-gradient(from 90deg,#8875ff,#3d9eff,#ff7eb3,#8875ff);
                                  border-radius:50%;"></div>
                      <div>
                        <div style="font-weight:600;font-size:15px;">
                          Anonymous user &nbsp;·&nbsp; {mu.get('age','?')} years old
                        </div>
                        <div style="font-size:11.5px;color:var(--muted);">
                          {safe(mu.get('social_situation','—'))} &nbsp;·&nbsp;
                          Baseline isolation {mu.get('loneliness_base','?')}/10
                        </div>
                      </div>
                    </div>
                    <div style="background:linear-gradient(135deg,#8875ff,#3d9eff);color:white;
                                border-radius:20px;padding:5px 16px;font-weight:700;font-size:14px;">
                      {pct}%
                    </div>
                  </div>
                  <div style="margin-bottom:10px;">{tags}</div>
                  <div style="font-size:12px;color:var(--muted);line-height:1.6;">{safe(m['explanation'])}</div>
                </div>""", unsafe_allow_html=True)

                if other_id in conn_ids:
                    st.success("Already connected")
                elif other_id in sent_ids:
                    st.info("Invitation already sent — awaiting response")
                else:
                    inv_msg = st.text_input(
                        "Optional message with your invitation",
                        placeholder="e.g. I noticed we share similar experiences...",
                        key=f"inv_msg_{i}")
                    if st.button("Send anonymous invitation", key=f"inv_{i}"):
                        result = send_invitation(user_id, other_id, inv_msg or "")
                        if result:
                            st.success("Invitation sent anonymously. They can accept or decline.")
                        else:
                            st.warning("You already sent an invitation to this person.")
                        st.rerun()

        st.markdown("""<div style="text-align:center;margin-top:24px;
                        font-size:10.5px;color:var(--muted2);">
          Full anonymity guaranteed &nbsp;·&nbsp; No personal data shared &nbsp;·&nbsp; Mutual consent required
        </div>""", unsafe_allow_html=True)

    # ── TAB: Inbox ─────────────────────────────────────────────
    with tab_inbox:
        pending = get_pending_invitations(user_id)

        if not pending:
            st.markdown("""<div style="text-align:center;padding:40px;color:var(--muted);">
              <div style="font-size:18px;font-family:'Playfair Display',serif;margin-bottom:8px;">
                No pending invitations
              </div>
              <p style="font-size:13px;">When someone finds you compatible, their invitation will appear here.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"**{len(pending)} invitation(s) waiting for your response**")
            st.markdown("<br>", unsafe_allow_html=True)
            for inv in pending:
                try:
                    ints = json.loads(inv.get("interests") or "[]")
                except Exception:
                    ints = []
                tags = " ".join([f'<span class="tag">{safe(t)}</span>' for t in ints[:4]])
                sent_at = inv["created_at"][:16] if inv.get("created_at") else ""
                msg_html = (f'<div style="font-size:12.5px;color:var(--muted);margin:10px 0;'
                            f'font-style:italic;">"{safe(inv["message"])}"</div>'
                            if inv.get("message") else "")

                st.markdown(f"""<div class="inv-card">
                  <div style="display:flex;align-items:center;gap:14px;margin-bottom:12px;">
                    <div style="width:38px;height:38px;flex-shrink:0;
                                background:conic-gradient(from 270deg,#ff7eb3,#8875ff,#3d9eff,#ff7eb3);
                                border-radius:50%;"></div>
                    <div>
                      <div style="font-weight:600;font-size:14px;">
                        Anonymous user &nbsp;·&nbsp; {inv.get('age','?')} years old
                      </div>
                      <div style="font-size:11px;color:var(--muted);">
                        {safe(inv.get('social_situation','—'))} &nbsp;·&nbsp; Sent {sent_at}
                      </div>
                    </div>
                  </div>
                  {tags}
                  {msg_html}
                </div>""", unsafe_allow_html=True)

                col_acc, col_dec, col_sp = st.columns([1, 1, 3])
                with col_acc:
                    if st.button("Accept", key=f"acc_{inv['id']}"):
                        respond_invitation(inv["id"], user_id, accept=True)
                        st.success("Connection accepted! You can now message each other.")
                        st.rerun()
                with col_dec:
                    if st.button("Decline", key=f"dec_{inv['id']}"):
                        respond_invitation(inv["id"], user_id, accept=False)
                        st.info("Invitation declined.")
                        st.rerun()

    # ── TAB: Sent invitations ──────────────────────────────────
    with tab_sent:
        sent = get_sent_invitations(user_id)
        if not sent:
            st.markdown("""<div style="text-align:center;padding:40px;color:var(--muted);">
              <p style="font-size:13px;">You have not sent any invitations yet.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"**{len(sent)} invitation(s) sent**")
            for inv in sent:
                status_color = {
                    "pending":  "#f5c842",
                    "accepted": "#2dd4a0",
                    "declined": "#ff6b6b",
                }.get(inv["status"], "#8875ff")
                status_label = inv["status"].capitalize()
                sent_at = inv["created_at"][:16] if inv.get("created_at") else ""
                resp_at = f" &nbsp;·&nbsp; Responded {inv['responded_at'][:16]}" if inv.get("responded_at") else ""

                st.markdown(f"""<div class="panel-sm" style="display:flex;justify-content:space-between;align-items:center;">
                  <div>
                    <div style="font-size:13px;font-weight:500;">
                      Anonymous user &nbsp;·&nbsp; {inv.get('age','?')} years old
                    </div>
                    <div style="font-size:11px;color:var(--muted);">
                      {safe(inv.get('social_situation','—'))} &nbsp;·&nbsp; Sent {sent_at}{resp_at}
                    </div>
                  </div>
                  <span class="badge" style="background:rgba(0,0,0,.2);
                        color:{status_color};border:1px solid {status_color}44;">
                    {status_label}
                  </span>
                </div>""", unsafe_allow_html=True)

    # ── TAB: My connections + messaging ───────────────────────
    with tab_connections:
        connections = get_accepted_connections(user_id)
        if not connections:
            st.markdown("""<div style="text-align:center;padding:40px;color:var(--muted);">
              <div style="font-size:18px;font-family:'Playfair Display',serif;margin-bottom:8px;">
                No connections yet
              </div>
              <p style="font-size:13px;">
                Once someone accepts your invitation (or you accept theirs),
                your connection will appear here.
              </p>
            </div>""", unsafe_allow_html=True)
        else:
            # If a chat is open, show it; otherwise show connection list
            active = st.session_state.active_peer_chat

            if active is not None:
                # ── OPEN CHAT ──────────────────────────────────
                # Find the connection info for this user
                conn_info = next((c for c in connections
                                  if (c["sender_id"] == active or c["receiver_id"] == active)), None)
                other_id  = active

                if st.button("Back to connections", key="back_to_list"):
                    st.session_state.active_peer_chat = None
                    st.rerun()

                resp = conn_info.get("responded_at","")[:10] if conn_info else ""
                st.markdown(f"""<div class="inv-accepted" style="margin-bottom:14px;">
                  <div style="display:flex;align-items:center;gap:12px;">
                    <div style="width:36px;height:36px;flex-shrink:0;
                                background:conic-gradient(from 120deg,#2dd4a0,#3d9eff,#8875ff,#2dd4a0);
                                border-radius:50%;"></div>
                    <div>
                      <div style="font-weight:600;font-size:14px;">
                        Anonymous user &nbsp;·&nbsp; {conn_info.get('age','?') if conn_info else '?'} years old
                      </div>
                      <div style="font-size:11px;color:var(--muted);">
                        Connected {resp} &nbsp;·&nbsp; Messages are anonymous
                      </div>
                    </div>
                    <span class="badge s" style="margin-left:auto;">Connected</span>
                  </div>
                </div>""", unsafe_allow_html=True)

                # Load conversation
                msgs = get_peer_conversation(user_id, other_id, limit=100)

                st.markdown('<div class="div"></div>', unsafe_allow_html=True)
                if not msgs:
                    st.info("No messages yet. Send the first one below.")
                else:
                    for m in msgs:
                        is_me = m["sender_id"] == user_id
                        ts    = m["sent_at"][11:16] if m.get("sent_at") else ""
                        if is_me:
                            with st.chat_message("user"):
                                st.write(m["message"])
                                st.caption(ts)
                        else:
                            with st.chat_message("assistant", avatar="👤"):
                                st.write(m["message"])
                                st.caption(ts)

                st.markdown('<div class="div"></div>', unsafe_allow_html=True)

                peer_msg = st.text_area(
                    "Your message",
                    placeholder="Write something to your connection...",
                    height=85, key=f"peer_input_{other_id}",
                    label_visibility="collapsed")

                if st.button("Send message", key=f"peer_send_{other_id}", use_container_width=True):
                    if peer_msg.strip():
                        send_peer_message(user_id, other_id, peer_msg.strip())
                        st.rerun()

            else:
                # ── CONNECTION LIST ────────────────────────────
                total_unread = count_unread_peer_messages(user_id)
                if total_unread:
                    st.markdown(f'<div style="margin-bottom:12px;font-size:13px;color:var(--r);">'
                                f'{total_unread} unread message(s)</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f"**{len(connections)} active connection(s)**")
                st.markdown("<br>", unsafe_allow_html=True)

                for conn in connections:
                    other_id = conn["sender_id"] if conn["sender_id"] != user_id else conn["receiver_id"]
                    try:
                        ints = json.loads(conn.get("interests") or "[]")
                    except Exception:
                        ints = []
                    unread   = count_unread_from(user_id, other_id)
                    last_msg = get_last_peer_message(user_id, other_id)
                    resp     = conn.get("responded_at","")[:10] if conn.get("responded_at") else ""

                    with st.container():
                        st.markdown('<div class="inv-accepted">', unsafe_allow_html=True)
                        col_info, col_btn = st.columns([4, 1])
                        with col_info:
                            unread_str = f"  ·  {unread} unread" if unread else ""
                            st.markdown(f"**Anonymous user · {conn.get('age','?')} years old{unread_str}**")
                            sit = conn.get('social_situation') or '—'
                            st.caption(f"{sit}  ·  Connected {resp}")
                            if ints:
                                tags_html = " ".join(f'<span class="tag">{safe(t)}</span>' for t in ints[:4])
                                st.markdown(tags_html, unsafe_allow_html=True)
                            if last_msg:
                                who     = "You: " if last_msg["sender_id"] == user_id else "Them: "
                                preview = last_msg["message"][:55]
                                if len(last_msg["message"]) > 55:
                                    preview += "..."
                                st.caption(f"{who}{preview}")
                        with col_btn:
                            st.write("")
                            if st.button("Open chat", key=f"open_chat_{other_id}"):
                                st.session_state.active_peer_chat = other_id
                                st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:18px 0 12px;text-align:center;">
          <div style="width:42px;height:42px;margin:0 auto 10px;border-radius:50%;
                      background:conic-gradient(from 180deg,#8875ff,#3d9eff,#ff7eb3,#8875ff);
                      box-shadow:0 0 28px rgba(136,117,255,.4);"></div>
          <div style="font-family:'Playfair Display',serif;font-size:21px;letter-spacing:-.5px;
                      background:linear-gradient(135deg,#b8acff,#7ecfff);
                      -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            BridgeMind
          </div>
          <div style="font-size:9px;color:var(--muted);letter-spacing:2.5px;margin-top:3px;
                      text-transform:uppercase;">Emotional AI</div>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.user:
            u = st.session_state.user
            streak         = get_streak(u["id"])
            entries        = get_today_entry_count(u["id"])
            pending_count  = count_pending_invitations(u["id"])
            unread_msgs    = count_unread_peer_messages(u["id"])

            st.markdown(f"""
            <div style="background:var(--glass);border:1px solid var(--border);
                        border-radius:10px;padding:10px 13px;margin:8px 0 14px;">
              <div style="font-size:13px;font-weight:600;">{safe(u['username'])}</div>
              <div style="font-size:10.5px;color:var(--muted);margin-top:3px;">
                {safe(u.get('social_situation','—'))} &nbsp;·&nbsp; Age {u.get('age','?')}
              </div>
              <div style="display:flex;gap:14px;margin-top:9px;">
                <div>
                  <div style="font-family:'Playfair Display',serif;font-size:20px;color:var(--v);">{streak}</div>
                  <div style="font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;">streak</div>
                </div>
                <div>
                  <div style="font-family:'Playfair Display',serif;font-size:20px;color:var(--b);">{entries}</div>
                  <div style="font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;">today</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.divider()

            for key, label in {
                "daily":     "Daily check-in",
                "dashboard": "My history",
            }.items():
                if st.button(label, key=f"nav_{key}", use_container_width=True):
                    st.session_state.page = key; st.rerun()

            # Show pending count badge on matching nav button
            match_label = "Find connection"
            notifs = []
            if pending_count > 0: notifs.append(f"{pending_count} invite{'s' if pending_count>1 else ''}")
            if unread_msgs  > 0: notifs.append(f"{unread_msgs} msg{'s' if unread_msgs>1 else ''}")
            if notifs: match_label += f"  ({', '.join(notifs)})"
            if st.button(match_label, key="nav_matching", use_container_width=True):
                st.session_state.page = "matching"; st.rerun()

            st.divider()

            model_ok  = Path("models/nlp_model.pkl").exists()
            col_m     = "#2dd4a0" if model_ok else "#f5c842"
            st.markdown(
                f'<p style="font-size:10.5px;color:{col_m};">'
                f'{"NLP model active" if model_ok else "Fallback mode active"}</p>',
                unsafe_allow_html=True)

            if st.button("Sign out", key="nav_lo", use_container_width=True):
                st.session_state.user     = None
                st.session_state.page     = "login"
                st.session_state.analyzed = False
                st.session_state.turn     = 0
                st.rerun()


# ── Router ─────────────────────────────────────────────────────────────────────
sidebar()

if not st.session_state.user:
    page_login()
else:
    p = st.session_state.page
    if   p == "daily":     page_daily()
    elif p == "dashboard": page_dashboard()
    elif p == "matching":  page_matching()
    else:                  page_daily()