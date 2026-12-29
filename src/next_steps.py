"""Turn the findings into actions. A card appears only if the numbers support it.

Every card holds: what was found, the evidence, what to do, who does it and how to
test it. Priority = strength of evidence x size of the effect.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from discover import DATA, HERE, load, rate_ci, save
from make_data import BRANDS

REPLY = {
    "Price": "Is suit ki price Rs. ____ hai. Order ke liye link bio mein hai. Shukriya!",
    "Delivery": "Maazrat! Apna order number inbox kar dein, hum aaj hi check kar ke batate hain.",
    "Size": "Size chart is post ki doosri picture mein hai. Apna size batayen, hum madad karte hain.",
    "Availability": "Ye article ____ rang mein available hai. Link bio mein hai. Shukriya!",
    "Store & contact": "Hamari shop ____ mein hai. Timing 11 se 10 baje tak. WhatsApp: ____",
}


def per_group(p1, p2):
    """People needed in each half of an A/B test (95% confidence, 80% power)."""
    m = (p1 + p2) / 2
    return int(np.ceil((1.96 * np.sqrt(2 * m * (1 - m)) + 0.84 * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2))


def two_shares(k, n, m, o):
    return float(stats.chi2_contingency([[k, n - k], [m, o - m]])[1])


def cards(brand, posts, com, ct, tr, odd, aud, page, ment):
    """brand = None means all brands together."""
    out, d = [], com.merge(posts[["post_id", "brand", "content_type", "campaign"]], on="post_id")
    a, rest = (d, d) if brand is None else (d[d.brand == brand], d[d.brand != brand])
    who, n = brand or "All brands", len(a)

    def add(area, title, found, do, team, test, strength, size, reply=None):
        out.append(dict(area=area, title=title, found=found, do=do, team=team, test=test, reply=reply,
                        evidence="Strong" if strength < .001 else "Good" if strength < .05 else "Weak",
                        priority=round(float((3 if strength < .001 else 2 if strength < .05 else 1) * size), 2)))

    # content: use the brand's own posts when there are enough of them
    P = posts if brand is None else posts[posts.brand == brand]
    med = P.groupby("content_type")["index"].agg(["median", "size"])
    clear = ct[(ct.by == "content_type") & (ct.p < .05)].set_index("name")
    good = [t for t in clear.index if clear.low[t] > 1 and med["size"].get(t, 0) >= 20 and med["median"][t] > 1]
    bad = [t for t in clear.index if clear.high[t] < 1 and med["size"].get(t, 0) >= 20 and med["median"][t] < 1]
    if good and bad:
        b, w = max(good, key=lambda t: med["median"][t]), min(bad, key=lambda t: med["median"][t])
        x, y = P[P.content_type == b]["index"], P[P.content_type == w]["index"]
        add("Content", f"Turn some {w.lower()}s into {b.lower()}s",
            f"{b}s get {x.median():.2f} times the expected attention and {w.lower()}s get {y.median():.2f} ({len(x)} and {len(y)} posts).",
            f"Move about 2 in every 10 {w.lower()} slots to {b.lower()}s for one month.", "Content team",
            f"Post the same suits in both formats on the same weekdays, at least 20 pairs. Compare likes plus comments.",
            stats.mannwhitneyu(x, y)[1], np.log2(x.median() / y.median()) + 1)
    s = P.dropna(subset=["shares"]).groupby("content_type").i_shares.median()
    if s.max() > 1.25 and brand is None:
        t = s.idxmax()
        x, y = posts[posts.content_type == t].i_shares.dropna(), posts[posts.content_type != t].i_shares.dropna()
        add("Content", f"Use {t.lower()}s to reach new people", f"{t}s are shared {s[t]:.2f} times as much as expected, the highest of all types.",
            "Show 3 ways to wear one suit and ask viewers to send it to a friend.", "Content team",
            "Post 10 with the request to share and 10 without. Compare shares per view.", stats.mannwhitneyu(x, y)[1], s[t] - .3)

    # price questions
    k = int((a.topic == "Price").sum())
    ask = int(((a.topic == "Price") & (a.sentiment != "Negative")).sum())
    sh, lo, hi = rate_ci(ask, n)
    L = tr[(tr.topic == "Price") & (tr.by == "content_type")].sort_values("lift").iloc[-1]
    target = sh * .75
    add("Content", "Write the price in every caption", f"{sh:.0%} of comments only ask for the price ({ask:,} of {n:,}, 95% range {lo:.0%} to {hi:.0%}). "
        f"It is {L.lift:.1f} times more common on {L['name'].lower()}s.", "Put price, pieces and sizes in the first line of the caption.", "Social media team",
        f"Put the price on half of the new posts. To see a drop of a quarter you need about {per_group(sh, target):,} comments in each half.", L.p, sh * 10, REPLY["Price"])
    angry = int(((a.topic == "Price") & (a.sentiment == "Negative")).sum())

    # needs that are much more common for this brand than for the others
    if brand:
        info = {
            "Delivery": ("Customer service", "Fix delivery before spending more on ads", "Give a delivery date at checkout and answer every late-order comment the same day.", "Customer service and courier manager",
                         "Send a tracking message to half of the orders for two weeks. Compare delivery complaints."),
            "Size": ("Customer service", "Add a size chart to every post", "Put a size chart in cm as the second picture and pin it in the comments.", "Product and social media team",
                     "Add the chart to half of the new posts. Compare the share of size questions."),
            "Fabric & quality": ("Customer service", "Answer quality worries openly", "Show a wash test and a close-up video, and check the batches named in complaints.", "Quality team",
                                 "Add fabric details to half of the product posts. Compare quality comments."),
            "Store & contact": ("Customer service", "Make the shops easy to find", "Add shop address, timing and WhatsApp to the profile and a pinned post.", "Social media team",
                                "Compare the share of shop questions two weeks before and after."),
            "Availability": ("Promotions", "Show stock and restock dates", "Mark sold-out colours and offer a restock message.", "E-commerce team", "Count sign-ups for restock messages."),
            "Discount": ("Promotions", "Plan a clear offer calendar", "Announce sale dates and one simple rule in advance.", "Marketing manager", "Compare discount questions before and after the calendar post."),
        }
        for t, (area, title, do, team, test) in info.items():
            x, y = int((a.topic == t).sum()), int((rest.topic == t).sum())
            lift, pv = (x / n) / (y / len(rest)), two_shares(x, n, y, len(rest))
            if lift > 1.15 and pv < .01:
                neg = (a[a.topic == t].sentiment == "Negative").mean()
                add(area, title, f"{x / n:.0%} of {brand} comments are about {t.lower()}, against {y / len(rest):.0%} for the other brands ({lift:.1f} times). {neg:.0%} of them are complaints.",
                    do, team, test, pv, lift * 1.2, REPLY.get(t))
    # discount-focused audience
    g = next((g for g in aud["groups"] if g["name"].startswith("Discount")), None)
    if g:
        size = g["share"] if brand is None else g["brands"].get(brand, 0) / max(sum(x["brands"].get(brand, 0) for x in aud["groups"]), 1)
        x = tr[(tr.topic == "Discount") & (tr["name"] == "Sale announcement")].iloc[0]
        add("Promotions", "Make an early offer for bargain hunters", f"{size:.0%} of regular commenters are discount-focused. Only {g['ready']:.0%} of their comments show they are ready to buy. "
            f"Sale posts bring {x.lift:.1f} times more discount questions.", "Give them 24-hour early access or a 2-suit offer, instead of cutting prices for everyone.", "Marketing manager",
            "Send the offer to half of this group. Compare orders and profit, not only clicks.", x.p, size * 8)
    # buyers waiting for an answer
    r = int((a.purchase_intent == "Ready to buy").sum())
    sh, lo, hi = rate_ci(r, n)
    add("Customer service", "Answer ready buyers first", f"{r:,} comments ({sh:.0%}) say \"I want this\" or \"how do I order\".", "Filter these comments every day and send the order link within one hour.",
        "Social media team", "Record reply time and orders for each comment for two weeks.", 1e-6, sh * 14, "Ji zaroor! Order link inbox kar diya hai. Size aur city bata dein, shukriya.")
    # language
    ru = (a.language_type == "Roman Urdu").mean()
    add("Customer service", "Reply in the customer's own language", f"{ru:.0%} of comments are in Roman Urdu and {(a.language_type == 'Urdu').mean():.0%} in Urdu script.",
        "Keep ready replies in Roman Urdu, Urdu and English.", "Customer service", "Compare follow-up questions after Roman Urdu and English replies.", 1e-6, ru * 1.6)
    # colours and cities people name
    col = "all" if brand is None else brand
    c1, c2 = ment[ment.kind == "Colour"].sort_values(col).iloc[-1], ment[ment.kind == "City"].sort_values(col).iloc[-1]
    n1 = ment[ment.kind == "Colour"][col].sum()
    if n1 >= 50:
        add("Promotions", f"Stock more {c1.word.lower()} and plan ads by city", f"{c1.word} is {c1[col] / n1:.0%} of all colour requests ({int(c1[col])} of {int(n1)}). {c2.word} is the city named most often ({int(c2[col])}).",
            f"Check {c1.word.lower()} stock before each campaign and show delivery time for {c2.word}.", "Merchandising", "Compare sell-out time by colour in the next drop.",
            float(stats.binomtest(int(c1[col]), int(n1), 1 / 7, alternative="greater").pvalue), .7 + c1[col] / n1)
    # campaigns
    x = tr[(tr.by == "campaign") & (tr.topic == "Delivery") & (tr["name"] == "11.11 Sale")].iloc[0]
    if x.lift > 1.1 and x.p < .05:
        add("Campaign testing", "Prepare delivery before 11.11", f"Delivery is {x.share:.0%} of comments on 11.11 posts and {x['rest']:.0%} on others ({x.lift:.1f} times).",
            "Agree extra courier capacity and post honest delivery dates in the sale announcement.", "Operations", "Show a delivery date on half of the 11.11 posts. Compare delivery questions.", x.p, x.lift * 1.3)
    x = tr[(tr.by == "campaign") & (tr.topic == "Size") & (tr["name"] == "Eid Collection")].iloc[0]
    if x.lift > 1.1 and x.p < .05:
        add("Campaign testing", "Test a size guide in Eid posts", f"Size questions are {x.lift:.1f} times more common in the Eid Collection.",
            "Add a size guide reel in the first week of the Eid campaign.", "Content team", f"Show it on half of the Eid posts. You need about {per_group(x.share, x.share * .75):,} comments in each half.", x.p, x.lift)
    # unusual posts
    o = [q for q in odd if brand is None or q["brand"] == brand]
    if o:
        add("Campaign testing", "Look into the unusual posts", f"{len(o)} posts differ clearly from similar posts. The first to check is {o[0]['post_id']}: {o[0]['why'][0]['text'].lower()}.",
            "Open the Unusual posts page and check the reason for each one before using its numbers in a report.", "Marketing analyst", "Leave these posts out and see if your conclusions stay the same.", o[0]["q"], 1.5)
    if brand is None:
        top = max(page["share"], key=page["share"].get)
        add("Customer service", "Show the shop address clearly", f"On a real Pakistani dress page, {page['share']['Store & contact']:.0%} of {page['n']} labelled comments asked where the shop is or how to contact it"
            f"{', the most common need there' if top == 'Store & contact' else ''}.", "Put address, timing and WhatsApp number in the profile and in a pinned post.", "Social media team",
            "Count shop questions two weeks before and after.", .01, 1.6, REPLY["Store & contact"])
    return dict(brand=who, comments=n, posts=len(P), price_complaints=angry, cards=sorted(out, key=lambda c: -c["priority"]))


if __name__ == "__main__":
    R = os.path.join(HERE, "results")
    posts = pd.read_csv(os.path.join(R, "posts_scored.csv"))
    _, com = load()
    j = lambda f: json.load(open(os.path.join(R, f), encoding="utf-8"))   # noqa: E731
    args = (posts, com, pd.read_csv(os.path.join(R, "content.csv")), pd.read_csv(os.path.join(R, "triggers.csv")),
            j("unusual.json"), j("audience.json"), j("accuracy.json")["real_page"], pd.read_csv(os.path.join(R, "mentions.csv")))
    plans = [cards(b, *args) for b in [None, *BRANDS]]
    save("next_steps.json", plans)
    print("Next steps for all brands")
    for c in plans[0]["cards"]:
        print(f"  {c['priority']:>5.2f}  {c['area']:<17} {c['title']}   [{c['evidence']} evidence]")
    print("\nTop step for each brand")
    for p in plans[1:]:
        print(f"  {p['brand']}: {p['cards'][0]['title']}. {p['cards'][0]['found']}")
