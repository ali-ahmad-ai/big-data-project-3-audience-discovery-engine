"""Make the SIMULATED data set: Table A (posts) and Table B (comments).

Every row carries record_type = SIMULATED. Brand A to Brand E are invented.
Nothing here is a measurement of a real brand. The effects hidden in the data
(for example "Brand C has slow delivery") are listed in EFFECTS so the engine's
findings can be checked against a known answer. The truth_*.csv files hold that
answer. The engine never reads them. Only the accuracy checks do.
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
SEED, N_POSTS, N_PEOPLE = 2026, 3000, 5000
TOPICS = ["Price", "Discount", "Delivery", "Availability", "Size", "Fabric & quality",
          "Purchase interest", "Store & contact", "Praise", "Other"]
SENT = {"+": "Positive", "0": "Neutral", "-": "Negative"}
INTENT = {"R": "Ready to buy", "Q": "Possible inquiry", "C": "Existing customer", "N": "No intent"}
LANG = {"en": "English", "ru": "Roman Urdu", "ur": "Urdu"}
BRANDS = {"Brand A": 1.6, "Brand B": 1.2, "Brand C": 1.0, "Brand D": 0.7, "Brand E": 0.5}
PLATFORMS = {"Instagram": (0.45, 1.0), "Facebook": (0.25, 0.6), "TikTok": (0.30, 1.5)}
#                       share  likes comments shares
CONTENT = {"Reel": (0.24, 1.35, 1.05, 1.25), "Product photo": (0.28, 0.80, 0.95, 0.65),
           "Influencer post": (0.12, 1.30, 0.95, 0.95), "Styling video": (0.14, 1.12, 0.90, 1.70),
           "Sale announcement": (0.12, 0.85, 1.55, 1.15), "Eid campaign": (0.10, 1.25, 1.15, 1.20)}
CAMPAIGNS = {"Everyday": (0.34, 1.0), "Summer Lawn": (0.22, 1.05), "Eid Collection": (0.18, 1.12),
             "11.11 Sale": (0.14, 1.10), "12.12 Sale": (0.12, 1.02)}
AGE = {"Everyday": (1, 330), "Summer Lawn": (150, 290), "Eid Collection": (200, 300),
       "11.11 Sale": (34, 52), "12.12 Sale": (4, 20)}
CITIES = ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar", "Quetta"]
CITY_P = [0.27, 0.24, 0.12, 0.10, 0.09, 0.08, 0.06, 0.04]
COLOURS, COLOUR_P = ["black", "white", "red", "blue", "green", "pink", "yellow"], [.34, .15, .13, .12, .10, .10, .06]
UR = {"black": "کالے", "white": "سفید", "red": "لال", "blue": "نیلے", "green": "سبز", "pink": "گلابی",
      "yellow": "پیلے", "Karachi": "کراچی", "Lahore": "لاہور", "Islamabad": "اسلام آباد",
      "Rawalpindi": "راولپنڈی", "Faisalabad": "فیصل آباد", "Multan": "ملتان", "Peshawar": "پشاور",
      "Quetta": "کوئٹہ", "suit": "سوٹ", "dress": "جوڑا", "medium": "میڈیم", "large": "لارج",
      "small": "سمال", "xl": "ایکس ایل"}

# audience groups: size and how much each talks about every topic (order of TOPICS)
GROUPS = {
    "Discount-focused": (0.20, [16, 44, 4, 5, 3, 3, 8, 3, 8, 6]),
    "Delivery-concerned": (0.16, [5, 4, 48, 7, 4, 7, 6, 8, 5, 6]),
    "Product and size checkers": (0.19, [9, 3, 5, 24, 26, 14, 6, 4, 5, 4]),
    "Ready buyers": (0.17, [18, 5, 8, 12, 7, 4, 34, 7, 3, 2]),
    "Quality critics": (0.11, [14, 4, 11, 4, 8, 45, 2, 3, 4, 5]),
    "Admirers": (0.17, [3, 2, 1, 3, 1, 4, 5, 2, 60, 19]),
}
EFFECTS = [  # planted effects: (column, value, topic, times more likely)
    ("brand", "Brand C", "Delivery", 2.0), ("brand", "Brand B", "Size", 1.9),
    ("brand", "Brand E", "Fabric & quality", 1.7), ("brand", "Brand D", "Store & contact", 1.9),
    ("content_type", "Product photo", "Price", 1.7), ("content_type", "Sale announcement", "Discount", 2.2),
    ("content_type", "Influencer post", "Availability", 1.5), ("content_type", "Styling video", "Fabric & quality", 1.3),
    ("campaign", "11.11 Sale", "Delivery", 1.5), ("campaign", "Eid Collection", "Size", 1.3)]
UNUSUAL = ["likes surge", "share surge", "likes without comments", "delivery complaints", "price backlash", "stock questions"]
SPELL = [("bohat", ["bht", "bohot", "buhat", "bahut", "boht"]), ("kya", ["kia", "kiya"]), ("hai", ["h", "hy", "he", "ha"]),
         ("nahi", ["nai", "nhi", "ni"]), ("please", ["plz", "pls", "plzz"]), ("mein", ["me", "main", "m", "mai"]),
         ("kitne", ["kitny", "kitnay"]), ("achi", ["achy", "achhi"]), ("ye", ["yeh", "ya"]), ("kahan", ["kaha", "khan", "kidhr"]),
         ("mujhe", ["muje", "mjhe", "mujhy"]), ("aur", ["or"]), ("size", ["saiz"]), ("the", ["da"]), ("you", ["u"]),
         ("order", ["oder"]), ("available", ["avail", "availble"]), ("karna", ["krna"]), ("kar", ["kr"]), ("chahiye", ["chahye", "chaiye"]),
         ("qeemat", ["qemat", "keemat"]), ("delivery", ["dilivery", "delivry"]), ("quality", ["qualty", "kwality"]), ("hain", ["hn", "hen"])]


def phrases():
    rows = []
    with open(os.path.join(HERE, "src", "phrases.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip() and line[0] != "#":
                topic, s, i, lang, text = line.rstrip("\n").split("|", 4)
                rows += [(topic, SENT[s], INTENT[i], LANG[lang], t.strip()) for t in text.split(" ; ")]
    p = pd.DataFrame(rows, columns=["topic", "sentiment", "purchase_intent", "language_type", "phrase"])
    p["phrase_id"] = range(len(p))
    return p


def write(r, phrase, lang):
    """Fill the slots, then add the spelling habits of real comments."""
    v = dict(i=r.choice(["suit", "dress"]), c=r.choice(CITIES, p=CITY_P), k=r.choice(COLOURS, p=COLOUR_P),
             z=r.choice(["medium", "large", "small", "xl"], p=[.3, .4, .15, .15]),
             p=r.choice(["3500", "4990", "6500", "8990"]), d=str(r.integers(6, 20)))
    if lang == "Urdu":
        v = {k: UR.get(x, x) for k, x in v.items()}
    t = phrase.format(**v)
    if lang != "Urdu":
        for word, forms in SPELL:
            if r.random() < 0.45:
                t = re.sub(rf"\b{word}\b", str(r.choice(forms)), t, flags=re.I)
        if r.random() < 0.55:
            t = t.lower()
        if r.random() < 0.08 and len(t) > 8:                 # a missing letter
            j = r.integers(1, len(t) - 1)
            t = t[:j] + t[j + 1:]
    if r.random() < 0.25:
        t = t.rstrip("?!.")
    u = r.random()
    return t + (" ???" if u < 0.04 else " 😍" if 0.04 <= u < 0.08 else " 🙏" if 0.08 <= u < 0.11 else "")


def make_posts(r):
    def pick(table):
        return r.choice(list(table), N_POSTS, p=[v[0] for v in table.values()])
    d = pd.DataFrame({"brand": r.choice(list(BRANDS), N_POSTS, p=[.26, .23, .21, .17, .13]),
                      "platform": pick(PLATFORMS), "campaign": pick(CAMPAIGNS), "content_type": pick(CONTENT)})
    d.loc[(d.content_type == "Eid campaign"), "campaign"] = "Eid Collection"
    d.loc[(d.content_type == "Sale announcement") & ~d.campaign.isin(["11.11 Sale", "12.12 Sale"]), "campaign"] = \
        r.choice(["11.11 Sale", "12.12 Sale", "Everyday"], ((d.content_type == "Sale announcement") & ~d.campaign.isin(["11.11 Sale", "12.12 Sale"])).sum())
    d["days_since_post"] = [int(r.integers(*AGE[c])) for c in d.campaign]
    size = d.brand.map(BRANDS) * d.platform.map({k: v[1] for k, v in PLATFORMS.items()})
    size = size * d.campaign.map({k: v[1] for k, v in CAMPAIGNS.items()}) * (1 - np.exp(-d.days_since_post / 4))
    luck = r.normal(0, 0.45, N_POSTS)                         # shared by all counts of a post
    col = lambda j: d.content_type.map({k: v[j] for k, v in CONTENT.items()}).to_numpy()  # noqa: E731
    likes = 1100 * size * col(1) * np.exp(luck + r.normal(0, 0.30, N_POSTS))
    comments = 75 * size * col(2) * np.exp(luck + r.normal(0, 0.35, N_POSTS))
    shares = 60 * size * col(3) * np.exp(luck + r.normal(0, 0.40, N_POSTS))
    views = 24000 * size * col(1) ** 0.8 * np.exp(luck + r.normal(0, 0.30, N_POSTS))
    odd = np.array([""] * N_POSTS, dtype=object)
    chosen = r.choice(np.flatnonzero(d.days_since_post > 3), 96, replace=False)
    for n, j in enumerate(chosen):
        odd[j] = UNUSUAL[n % 6]
    f = lambda kind, lo, hi: np.where(odd == kind, r.uniform(lo, hi, N_POSTS), 1)         # noqa: E731
    likes = likes * f("likes surge", 4, 8) * f("likes without comments", 5, 9)
    views = views * f("likes surge", 4, 8)
    comments = comments * f("likes surge", 2, 4) * f("likes without comments", .25, .5) * f("delivery complaints", 1.5, 3) * f("price backlash", 1.5, 3)
    shares = shares * f("share surge", 5, 10)
    d.insert(0, "post_id", [f"P{i + 1:04d}" for i in range(N_POSTS)])
    d.insert(5, "product_category", "Lawn suit")
    d["likes"], d["comments_count"] = likes.round().astype(int), comments.round().astype(int)
    d["shares"], d["views"] = pd.Series(shares.round()).astype("Int64"), pd.Series(views.round()).astype("Int64")
    hidden = (d.platform == "Instagram") & (r.random(N_POSTS) < 0.35)
    d.loc[hidden, "shares"] = pd.NA                           # "if available"
    d.loc[(d.content_type == "Product photo") & (d.platform != "TikTok"), "views"] = pd.NA
    d = d[["post_id", "brand", "platform", "campaign", "content_type", "product_category", "likes",
           "comments_count", "shares", "views", "days_since_post"]]
    return d.assign(source_url="", collection_date="2026-12-29", record_type="SIMULATED"), odd


def make_comments(r, posts, odd):
    bank = phrases()
    pool = {k: g for k, g in bank.groupby(["topic", "language_type"])}
    names = list(GROUPS)
    who = r.choice(len(names), N_PEOPLE, p=[g[0] for g in GROUPS.values()])
    taste = np.array([g[1] for g in GROUPS.values()], float)
    home = r.choice(len(BRANDS), N_PEOPLE)
    lang = r.choice(list(LANG.values()), N_PEOPLE, p=[.33, .57, .10])
    active = r.gamma(1.4, 1, N_PEOPLE)
    brand_p = []
    for b in range(len(BRANDS)):
        w = active * np.where(home == b, 3.0, 0.5)
        brand_p.append(np.cumsum(w / w.sum()))
    rows = []
    for j, p in enumerate(posts.itertuples()):
        boost = np.ones(len(TOPICS))
        for c, v, t, m in EFFECTS:
            if getattr(p, c) == v:
                boost[TOPICS.index(t)] *= m
        n = min(p.comments_count, r.poisson(7.5))
        storm = {"delivery complaints": "Delivery", "price backlash": "Price", "stock questions": "Availability"}.get(odd[j])
        if storm:
            n = max(n, int(r.integers(18, 34)))
        for person in np.searchsorted(brand_p[list(BRANDS).index(p.brand)], r.random(n)):
            w = taste[who[person]] * boost
            topic = storm if storm and r.random() < 0.6 else TOPICS[r.choice(len(TOPICS), p=w / w.sum())]
            lg = lang[person] if r.random() < 0.85 else "English"
            g = pool[(topic, lg)]
            bad = (g.sentiment == "Negative").to_numpy()
            share = 0.85 if storm in ("Delivery", "Price") and topic == storm else \
                0.65 if names[who[person]] == "Quality critics" else 0.40 if names[who[person]] == "Delivery-concerned" else 0.18
            if bad.any() and not bad.all():
                g = g[bad == (r.random() < share)]
            k = g.iloc[int(r.integers(len(g)))]
            rows.append((p.post_id, f"U{person + 1:04d}", write(r, k.phrase, lg), topic, k.sentiment,
                         k.purchase_intent, lg, k.phrase_id))
    d = pd.DataFrame(rows, columns=["post_id", "commenter_id", "comment_text", "topic", "sentiment",
                                    "purchase_intent", "language_type", "phrase_id"])
    stored = posts.post_id.map(d.post_id.value_counts()).fillna(0).astype(int)
    posts["comments_count"] = np.maximum(posts.comments_count, stored)   # a post cannot have fewer comments than we hold
    d.insert(0, "comment_id", [f"C{i + 1:05d}" for i in range(len(d))])
    return d, pd.DataFrame({"commenter_id": [f"U{i + 1:04d}" for i in range(N_PEOPLE)], "group": [names[w] for w in who]})


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    rng = np.random.default_rng(SEED)
    posts, odd = make_posts(rng)
    comments, people = make_comments(rng, posts, odd)
    posts.to_csv(os.path.join(DATA, "posts.csv"), index=False)
    comments[["comment_id", "post_id", "commenter_id", "comment_text"]].assign(record_type="SIMULATED").to_csv(
        os.path.join(DATA, "comments.csv"), index=False)
    comments.drop(columns=["comment_text", "post_id", "commenter_id"]).to_csv(os.path.join(DATA, "truth_comments.csv"), index=False)
    pd.DataFrame({"post_id": posts.post_id, "unusual": odd}).to_csv(os.path.join(DATA, "truth_posts.csv"), index=False)
    people.to_csv(os.path.join(DATA, "truth_people.csv"), index=False)
    print(f"Posts     {len(posts):>7,}   brands {posts.brand.nunique()}, platforms {posts.platform.nunique()}, content types {posts.content_type.nunique()}")
    print(f"Comments  {len(comments):>7,}   by {comments.commenter_id.nunique():,} commenters")
    print(f"Missing   shares {posts.shares.isna().mean():.0%}, views {posts.views.isna().mean():.0%} (kept empty, never set to 0)")
    print("\nSample comments")
    for t in comments.sample(8, random_state=4).comment_text:
        print("  " + t)
