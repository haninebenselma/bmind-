"""matching.py - BridgeMind v3"""
import json, math, random
from database import get_all_users, get_user_logs, save_match

ALL_INTERESTS = [
    "reading","music","sport","cooking","travel","gaming","cinema","nature",
    "art","technology","meditation","yoga","photography","gardening","volunteering",
    "writing","languages","animals","fitness","crafts"
]

def profile_vector(user, recent_iso=None):
    vec = [(user.get("age") or 25) / 100.0]
    iso = recent_iso if recent_iso is not None else (user.get("loneliness_base") or 5)
    vec.append(iso / 10.0)
    vec.append((user.get("stress_base") or 5) / 10.0)
    freq_map = {"rarely": 0.2, "sometimes": 0.5, "often": 0.8, "every day": 1.0}
    vec.append(freq_map.get(user.get("social_freq","sometimes"), 0.5))
    try:
        ints = json.loads(user.get("interests") or "[]")
    except Exception:
        ints = []
    for i in ALL_INTERESTS:
        vec.append(1.0 if i in ints else 0.0)
    return vec

def cosine_sim(v1, v2):
    dot = sum(a*b for a,b in zip(v1,v2))
    m1  = math.sqrt(sum(a**2 for a in v1))
    m2  = math.sqrt(sum(b**2 for b in v2))
    if m1==0 or m2==0: return 0.0
    return round(dot/(m1*m2), 3)

def recent_iso(user_id):
    logs = get_user_logs(user_id, limit=7)
    if not logs: return 5.0
    return sum(l["isolation"] for l in logs) / len(logs)

def explain(u1, u2, score):
    try:
        i1 = set(json.loads(u1.get("interests") or "[]"))
        i2 = set(json.loads(u2.get("interests") or "[]"))
        common = i1 & i2
    except Exception:
        common = set()
    reasons = []
    if common: reasons.append(f"shared interests: {', '.join(list(common)[:3])}")
    if abs((u1.get("age") or 25) - (u2.get("age") or 25)) <= 10:
        reasons.append("similar age range")
    if abs((u1.get("loneliness_base") or 5) - (u2.get("loneliness_base") or 5)) <= 2:
        reasons.append("similar experience with isolation")
    if not reasons: reasons.append("compatible emotional profile")
    return f"{', '.join(reasons)} — {int(score*100)}% compatibility"

def find_matches(current_user, top_n=3):
    all_users  = get_all_users()
    current_id = current_user.get("id")
    c_iso      = recent_iso(current_id)
    c_vec      = profile_vector(current_user, c_iso)
    results    = []
    for other in all_users:
        if other["id"] == current_id: continue
        o_iso  = recent_iso(other["id"])
        o_vec  = profile_vector(other, o_iso)
        score  = cosine_sim(c_vec, o_vec)
        if score < 0.35: continue
        results.append({
            "user":        other,
            "score":       score,
            "explanation": explain(current_user, other, score),
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    for r in results[:top_n]:
        save_match(current_id, r["user"]["id"], r["score"], r["explanation"])
    return results[:top_n]
