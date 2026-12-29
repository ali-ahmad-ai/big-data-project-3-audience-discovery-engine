"""Find patterns: which content works, which posts are unusual, who the audience is.

Input: data/posts.csv and data/comments_labelled.csv. No truth file is read here.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from make_data import DATA, HERE, TOPICS
from models import kmeans, rand_index, silhouette

LIMIT = 0.10                                                  # accept about 1 false alarm in 10 flags
NEEDS = [t for t in TOPICS if t not in ("Praise", "Other")]


def save(name, obj):
    with open(os.path.join(HERE, "results", name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def load():
    return (pd.read_csv(os.path.join(DATA, "posts.csv")),
            pd.read_csv(os.path.join(DATA, "comments_labelled.csv"), dtype=dict(comment_text=str)))


def adjust(p):
    """Benjamini-Hochberg: lowers the number of false alarms when many tests are run."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[o] = np.minimum(q, 1)
    return out


def median_ci(x):
    """Median with a 95% interval taken from the sorted values. No bell curve assumed."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(n / 2 - 0.98 * np.sqrt(n))), int(np.ceil(n / 2 + 0.98 * np.sqrt(n)))
    return float(np.median(x)), float(x[max(lo, 0)]), float(x[min(hi, n - 1)])


def rate_ci(k, n):
    """Wilson 95% interval for a share."""
    if not n:
        return 0.0, 0.0, 0.0
    z, p = 1.96, k / n
    m, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return float(p), float(m - h), float(m + h)


def expected(d, y, factors, rounds=8):
    """Robust regression of log(count) on the factors and post age.

    Returns the difference from the expected log value, and its usual spread.
    Posts far from the line get little weight, so unusual posts do not move it.
    """
    ok = y.notna().to_numpy()
    X = pd.get_dummies(d[factors], drop_first=True).astype(float)
    X = np.column_stack([np.ones(len(d)), X, np.log(d.days_since_post), np.exp(-d.days_since_post / 4)])
    t = np.log1p(y.astype(float).to_numpy())
    w = np.ones(ok.sum())
    for _ in range(rounds):
        s = np.sqrt(w)[:, None]
        beta = np.linalg.lstsq(X[ok] * s, t[ok] * s[:, 0], rcond=None)[0]
        e = t[ok] - X[ok] @ beta
        spread = 1.4826 * np.median(np.abs(e - np.median(e)))
        w = np.minimum(1, 1.5 * spread / np.maximum(np.abs(e), 1e-9))
    out = np.full(len(d), np.nan)
    out[ok] = e
    return out, spread


def content(p):
    """Attention index: 1.0 = what the brand, platform, campaign and age would predict."""
    base = ["brand", "platform", "campaign"]
    for name, col in [("index", None), ("i_likes", "likes"), ("i_comments", "comments_count"), ("i_shares", "shares"), ("i_views", "views")]:
        y = p.likes + p.comments_count if col is None else p[col]
        e, _ = expected(p, y, base)
        p[name] = np.exp(e - np.nanmedian(e))
    rows = []
    for by in ("content_type", "campaign"):
        if by == "campaign":                                  # compare campaigns without the campaign factor
            e, _ = expected(p, p.likes + p.comments_count, ["brand", "platform", "content_type"])
            p["c_index"] = np.exp(e - np.nanmedian(e))
        col = "index" if by == "content_type" else "c_index"
        for g, d in p.groupby(by):
            m, lo, hi = median_ci(d[col])
            rest = p[p[by] != g][col]
            u, pv = stats.mannwhitneyu(d[col], rest)
            rows.append(dict(by=by, name=g, posts=len(d), index=m, low=lo, high=hi, p=pv, effect=2 * u / len(d) / len(rest) - 1,
                             **{k: float(d["i_" + k].median()) for k in ("likes", "comments", "shares", "views")}))
    out = pd.DataFrame(rows)
    out["p"] = adjust(out.p)
    return out.sort_values(["by", "index"], ascending=[True, False]).reset_index(drop=True)


def triggers(p, c):
    """Which content type or campaign brings which question. Lift 1.5 = 1.5 times the usual share."""
    d, rows = c.merge(p[["post_id", "brand", "content_type", "campaign"]], on="post_id"), []
    for by in ("content_type", "campaign", "brand"):
        for g, a in d.groupby(by):
            b = d[d[by] != g]
            for t in NEEDS:
                k, m = (a.topic == t).sum(), (b.topic == t).sum()
                pv = stats.chi2_contingency([[k, len(a) - k], [m, len(b) - m]])[1]
                rows.append(dict(by=by, name=g, topic=t, comments=int(k), share=k / len(a), rest=m / len(b), lift=(k / len(a)) / (m / len(b)), p=pv))
    out = pd.DataFrame(rows)
    out["p"] = adjust(out.p)
    return out


def level(name, r):
    return f"{name} {r:.1f} times the expected level" if r >= 1 else f"{name} only {max(r, .01):.0%} of the expected level"


def unusual(p, c):
    """Compare every post with similar posts: same brand, platform, campaign, type and age."""
    f = ["brand", "platform", "campaign", "content_type"]
    signals = []
    names = {"likes": "Likes", "comments_count": "Comments", "shares": "Shares", "views": "Views"}
    e = {}
    for col, label in names.items():
        e[col], s = expected(p, p[col], f)
        signals.append((label, np.exp(e[col]), e[col] / s))
    for col, label in (("comments_count", "Comments per like"), ("shares", "Shares per like")):
        gap = e[col] - e["likes"]                             # cancels luck shared by all counts
        gap = gap - np.nanmedian(gap)
        signals.append((label, np.exp(gap), gap / (1.4826 * np.nanmedian(np.abs(gap)))))
    pv = {n: 2 * stats.norm.sf(np.abs(z)) for n, _, z in signals}
    ratio = {n: r for n, r, _ in signals}
    # comment patterns: is one need or complaint far more common than on similar posts?
    d = c.merge(p[["post_id", "content_type", "brand"]], on="post_id")
    d["sad"] = d.sentiment == "Negative"
    n = d.groupby("post_id").size().reindex(p.post_id).fillna(0).to_numpy()
    for t in NEEDS:
        for sad in (False, True):
            hit = (d.topic == t) & (d.sad if sad else True)
            k = hit.groupby(d.post_id).sum().reindex(p.post_id).fillna(0).to_numpy()
            both = hit.groupby([d.content_type, d.brand]).mean()
            base = np.maximum([both.get((a, b), hit.mean()) for a, b in zip(p.content_type, p.brand)], 0.01)
            label = f"{t} {'complaints' if sad else 'comments'}"
            # posts from one brand differ a little from each other, so allow for 1.3 times the base
            pv[label] = stats.binom.sf(k - 1, n, np.minimum(base * 1.3, .9))
            pv[label][k < 5] = 1
            ratio[label] = np.divide(k / np.maximum(n, 1), base)
            p["_n"] = n
            p["_k_" + label] = k
    P = pd.DataFrame(pv).fillna(1)
    numbers = [n for n, _, _ in signals]
    texts = [x for x in P if x not in numbers]
    best = np.minimum(1, np.minimum(P[numbers].min(axis=1) * len(numbers), P[texts].min(axis=1) * len(texts)) * 2)
    p["q"] = adjust(best)
    rows = []
    for i in np.flatnonzero(p.q < LIMIT):
        q = p.iloc[i]
        order = P.iloc[i].sort_values()
        why, seen = [], set()
        for x in order.index[order < 0.001][:6]:
            kind = x.rsplit(" ", 1)[0]
            if kind in seen:
                continue
            seen.add(kind)
            if x in numbers:
                why.append(dict(signal=x, ratio=float(ratio[x][i]), text=level(x, ratio[x][i])))
            else:
                why.append(dict(signal=x, ratio=float(ratio[x][i]), text=f"{x}: {int(q['_k_' + x])} of {int(q['_n'])} sampled comments, {ratio[x][i]:.1f} times the usual share"))
        if not why:
            continue
        s = {w["signal"]: w["ratio"] for w in why}
        big = lambda k: s.get(k, 1) > 1                       # noqa: E731
        first = why[0]["signal"]
        if any(x in s for x in texts) and (first in texts or not any(big(k) for k in ("Likes", "Views", "Shares"))):
            topic = next(x for x in s if x in texts)
            check = {"Delivery": "Check courier and order records for this campaign.", "Price": "Review the price shown and compare with similar suits.",
                     "Availability": "Check stock and restock dates."}.get(topic.rsplit(" ", 1)[0], "Read the comments and answer the common question.")
        elif s.get("Comments per like", 1) < 1:
            check = "Few comments for its likes. Check for paid boosting or fake likes."
        elif big("Shares") or big("Shares per like"):
            check = "People are passing this on. Find out why and test the idea again."
        elif big("Likes") or big("Views"):
            check = "Strong reach. Check if it was boosted. If not, reuse the idea."
        else:
            check = "Lower than similar posts. Check timing, caption and visibility."
        rows.append(dict(post_id=q.post_id, brand=q.brand, platform=q.platform, campaign=q.campaign, content_type=q.content_type,
                         likes=int(q.likes), comments=int(q.comments_count), shares=None if pd.isna(q.shares) else int(q.shares),
                         views=None if pd.isna(q["views"]) else int(q["views"]), q=float(q.q), why=why[:3], check=check))
    p.drop(columns=[x for x in p if x[0] == "_"], inplace=True)
    return sorted(rows, key=lambda r: r["q"])


def audience(c, p, least=3):
    """Group commenters by what they talk about. The number of groups is chosen by the data."""
    X = pd.crosstab(c.commenter_id, c.topic).reindex(columns=TOPICS, fill_value=0)
    X = X[X.sum(axis=1) >= least]
    n = X.sum(axis=1).to_numpy()[:, None]
    usual = c.topic.value_counts(normalize=True).reindex(TOPICS).to_numpy()
    share = (X.to_numpy() + 2 * usual) / (n + 2)              # pull people with few comments to the average
    Z = np.sqrt(share)                                        # Hellinger scale, suited to shares
    trials = []
    for k in range(3, 10):
        lab, C = kmeans(Z, k, seed=1, starts=6)
        same = []
        for s in range(4):                                    # do the groups return on a resample?
            i = np.random.default_rng(s).choice(len(Z), len(Z))
            _, C2 = kmeans(Z[i], k, seed=s + 10, starts=4)
            same.append(rand_index(lab, ((Z[:, None] - C2[None]) ** 2).sum(-1).argmin(1)))
        trials.append(dict(groups=k, silhouette=silhouette(Z, lab), stability=float(np.mean(same))))
    # the finest split that returns on a resample and separates people almost as well as the best one
    good = [t for t in trials if t["stability"] >= 0.80] or trials
    top = max(t["silhouette"] for t in good)
    k = max(t["groups"] for t in good if t["silhouette"] >= top - 0.01)
    lab, _ = kmeans(Z, k, seed=1, starts=20)
    who = pd.Series(lab, X.index)
    d = c[c.commenter_id.isin(who.index)].assign(g=lambda x: x.commenter_id.map(who)).merge(p[["post_id", "brand"]], on="post_id")
    names = {"Price": "Price askers", "Discount": "Discount-focused commenters", "Delivery": "Delivery-concerned shoppers",
             "Availability": "Availability seekers", "Size": "Size checkers", "Fabric & quality": "Fabric and quality checkers",
             "Purchase interest": "Ready buyers", "Store & contact": "Store visitors", "Praise": "Admirers", "Other": "Casual commenters"}
    pairs = {frozenset(("Size", "Availability")): "Size and stock checkers", frozenset(("Size", "Fabric & quality")): "Size and fabric checkers",
             frozenset(("Fabric & quality", "Availability")): "Product detail checkers"}
    rows, used = [], set()
    for g, a in d.groupby("g"):
        t = a.topic.value_counts(normalize=True).reindex(TOPICS).fillna(0)
        lift = (t / usual).to_numpy() * np.sqrt(t.to_numpy())
        o = np.argsort(-lift)
        name = next(names[TOPICS[j]] for j in o if names[TOPICS[j]] not in used)
        if lift[o[1]] > 0.6 * lift[o[0]]:                     # two needs of similar strength
            name = pairs.get(frozenset((TOPICS[o[0]], TOPICS[o[1]])), name)
        used.add(name)
        rows.append(dict(group=int(g), name=name, people=int((who == g).sum()), share=float((who == g).mean()), comments=len(a),
                         topics=t.round(4).to_dict(), negative=float((a.sentiment == "Negative").mean()),
                         ready=float((a.purchase_intent == "Ready to buy").mean()), customers=float((a.purchase_intent == "Existing customer").mean()),
                         languages=a.language_type.value_counts(normalize=True).round(3).to_dict(),
                         brands=a.groupby("brand").commenter_id.nunique().to_dict(),
                         examples=a[a.topic == t.idxmax()].comment_text.drop_duplicates().sample(4, random_state=2).tolist()))
    named = {r["group"]: r["name"] for r in rows}
    who.map(named).rename("group").to_csv(os.path.join(HERE, "results", "commenter_groups.csv"))
    return dict(groups=sorted(rows, key=lambda r: -r["people"]), trials=trials, chosen=k, people=len(who), least=least)


WORDS = {"Karachi": "karachi کراچی", "Lahore": "lahore لاہور", "Islamabad": "islamabad اسلام", "Rawalpindi": "rawalpindi pindi راولپنڈی",
         "Faisalabad": "faisalabad فیصل", "Multan": "multan ملتان", "Peshawar": "peshawar پشاور", "Quetta": "quetta کوئٹہ",
         "Black": "black کالے", "White": "white سفید", "Red": "red لال", "Blue": "blue نیلے", "Green": "green سبز", "Pink": "pink گلابی", "Yellow": "yellow پیلے",
         "Small": "small سمال", "Medium": "medium میڈیم", "Large": "large لارج", "XL": "xl ایکس"}


def mentions(c, p):
    """Cities, colours and sizes that people name when they ask for something."""
    d = c[c.topic.isin(["Availability", "Size", "Delivery", "Purchase interest", "Store & contact", "Price"])].merge(p[["post_id", "brand"]], on="post_id")
    low, rows = d.comment_text.str.lower().fillna(""), []
    for j, (w, forms) in enumerate(WORDS.items()):
        hit = low.str.contains("|".join(rf"\b{x}" for x in forms.split()), regex=True)
        rows.append(dict(kind="City" if j < 8 else "Colour" if j < 15 else "Size", word=w, all=int(hit.sum()), **d[hit].brand.value_counts().to_dict()))
    return pd.DataFrame(rows).fillna(0)


def check(found, groups):
    """Compare with the hidden answers. Used only to report accuracy."""
    t = pd.read_csv(os.path.join(DATA, "truth_posts.csv")).fillna("").set_index("post_id").unusual
    f = {r["post_id"] for r in found}
    planted = set(t[t != ""].index)
    kinds = {k: float(np.mean([i in f for i in t[t == k].index])) for k in sorted(set(t)) if k}
    people = pd.read_csv(os.path.join(DATA, "truth_people.csv")).set_index("commenter_id").group
    g = pd.read_csv(os.path.join(HERE, "results", "commenter_groups.csv"), index_col=0).group
    truth = people.loc[g.index]
    cross = pd.crosstab(g, truth)
    n = pd.read_csv(os.path.join(DATA, "comments.csv")).commenter_id.value_counts().loc[g.index]
    busy = (n >= 8).to_numpy()
    return dict(planted=len(planted), found=len(f), correct=len(f & planted), precision=len(f & planted) / max(len(f), 1),
                recall=len(f & planted) / len(planted), kinds=kinds, group_match=rand_index(g.to_numpy(), truth.to_numpy()),
                group_match_busy=rand_index(g.to_numpy()[busy], truth.to_numpy()[busy]),
                purity=float(cross.max(axis=1).sum() / cross.values.sum()), biggest=float(truth.value_counts(normalize=True).iloc[0]))


def fresh(seeds=(11, 12, 13)):
    """Repeat the unusual-post test on new simulated data that played no part in the design."""
    from make_data import make_comments, make_posts
    out = []
    for seed in seeds:
        r = np.random.default_rng(seed)
        p, odd = make_posts(r)
        c, _ = make_comments(r, p, odd)
        wrong = r.random(len(c)) < 0.14                       # same share of topic mistakes as the model
        c.loc[wrong, "topic"] = r.choice(TOPICS, wrong.sum())
        p[["shares", "views"]] = p[["shares", "views"]].astype(float)
        f = {x["post_id"] for x in unusual(p, c)}
        t = set(p.post_id[odd != ""])
        out.append(dict(seed=seed, planted=len(t), found=len(f), recall=len(f & t) / len(t), precision=len(f & t) / max(len(f), 1)))
    return out


if __name__ == "__main__":
    posts, comments = load()
    ct = content(posts)
    tr = triggers(posts, comments)
    odd = unusual(posts, comments)
    au = audience(comments, posts)
    mentions(comments, posts).to_csv(os.path.join(HERE, "results", "mentions.csv"), index=False)
    ct.round(5).to_csv(os.path.join(HERE, "results", "content.csv"), index=False)
    tr.round(5).to_csv(os.path.join(HERE, "results", "triggers.csv"), index=False)
    posts.round(4).to_csv(os.path.join(HERE, "results", "posts_scored.csv"), index=False)
    ck = check(odd, au)
    ck["fresh"] = fresh()
    save("unusual.json", odd), save("audience.json", au), save("check.json", ck)
    print("1. Attention index by content type (1.00 = expected for that brand, platform, campaign and age)")
    for r in ct[ct.by == "content_type"].itertuples():
        print(f"   {r.name:<19}{r.index:5.2f}   95% range {r.low:.2f} to {r.high:.2f}   {r.posts:>4} posts   {'clear' if r.p < .05 and not r.low <= 1 <= r.high else 'not clear'}")
    print("\n2. Strongest links between content and questions")
    for r in tr[(tr.p < .05) & (tr.by != "brand")].sort_values("lift", ascending=False).head(6).itertuples():
        print(f"   {r.name:<19}{r.topic:<19}{r.lift:.2f} times the usual share")
    print(f"\n3. Unusual posts: {len(odd)} of {len(posts):,}")
    print(f"   {ck['correct']} of {ck['planted']} planted cases found ({ck['recall']:.0%}); {ck['precision']:.0%} of flags were planted cases")
    print("   On 3 new data sets: found " + ", ".join(f"{x['recall']:.0%}" for x in ck["fresh"]) + "; correct flags " + ", ".join(f"{x['precision']:.0%}" for x in ck["fresh"]))
    print(f"\n4. Audience: {au['people']:,} commenters with {au['least']} or more comments, {au['chosen']} groups")
    for g in au["groups"]:
        print(f"   {g['name']:<30}{g['share']:>5.0%}   negative {g['negative']:.0%}   ready to buy {g['ready']:.0%}")
    print(f"   Match with the hidden groups: {ck['purity']:.0%} of people (guessing the largest group: {ck['biggest']:.0%})")
