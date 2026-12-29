"""Teach the engine to read comments: language, topic, sentiment and purchase intent.

Accuracy is measured on text the model has not seen:
  1. New phrases    simulated comments whose phrase was left out of training (5 folds)
  2. Real topics    real public Roman Urdu comments labelled by hand (src/real_labels.txt)
  3. Real sentiment 20% of the real public data set, with its own labels
The labels used by the rest of the engine come from test 1, so they contain the
model's real mistakes instead of a perfect answer.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from make_data import DATA, HERE, INTENT, SENT, TOPICS
from models import URDU, Softmax, Tfidf, scores

REAL = os.path.join(DATA, "real_roman_urdu.csv")              # downloaded, not in the repository
COMMIT = "762ba24484024855798ef15d248e45f12a410de3"
URL = f"https://raw.githubusercontent.com/Smat26/Roman-Urdu-Dataset/{COMMIT}/Dataset/Roman%20Urdu%20DataSet.csv"
LETTER = dict(P="Price", D="Discount", V="Delivery", A="Availability", S="Size", F="Fabric & quality",
              B="Purchase interest", L="Store & contact", R="Praise", O="Other")
HEADS = {"topic": TOPICS, "sentiment": list(SENT.values()), "purchase_intent": list(INTENT.values())}


def load_real():
    if not os.path.exists(REAL):
        urllib.request.urlretrieve(URL, REAL)
    d = pd.read_csv(REAL, header=None, encoding="utf-8", usecols=[0, 1], names=["text", "sentiment"])
    d["sentiment"] = d.sentiment.replace({"Neative": "Negative"})
    codes = {}
    for line in open(os.path.join(HERE, "src", "real_labels.txt"), encoding="utf-8"):
        if line[0] != "#":
            codes.update({int(c[:-1]): LETTER[c[-1]] for c in line.split()})
    named = d.loc[list(codes)].assign(topic=list(codes.values()))
    named = named.assign(k=named.text.str.lower().str.strip()).drop_duplicates("k")
    rest = d.drop(index=list(codes)).dropna()
    rest = rest[rest.sentiment.isin(SENT.values())]
    rest = rest.assign(k=rest.text.str.lower().str.strip()).drop_duplicates("k")
    return named, rest[~rest.k.isin(named.k)]


def fit(texts, labels, weight=None, penalty=2.0, top=6000):
    v = Tfidf(top)
    X = v.fit(texts)
    return v, Softmax(penalty).fit(X, labels, weight)


def language(texts, model):
    v, m = model
    return np.where([bool(URDU.search(t)) for t in texts], "Urdu", m.predict(v.transform(texts)))


def main():
    c = pd.read_csv(os.path.join(DATA, "comments.csv"))
    t = pd.read_csv(os.path.join(DATA, "truth_comments.csv"))
    assert (c.comment_id == t.comment_id).all()
    text = c.comment_text.astype(str).to_numpy()
    named, rest = load_real()
    r = np.random.default_rng(3)
    order = r.permutation(len(rest))
    cut = len(rest) // 5
    test, train = rest.iloc[order[:cut]], rest.iloc[order[cut:]]
    print(f"Simulated comments {len(c):,}   real comments {len(rest):,}   hand-labelled real comments {len(named)}")

    # 1. new phrases: every phrase is in exactly one fold
    fold = r.permutation(t.phrase_id.max() + 1)[t.phrase_id] % 5
    guess = {h: np.empty(len(c), dtype=object) for h in [*HEADS, "language_type"]}
    latin = (t.language_type != "Urdu").to_numpy()
    for f in range(5):
        a, b = fold != f, fold == f
        v = Tfidf()
        X, Z = v.fit(text[a]), v.transform(text[b])
        for h in HEADS:
            guess[h][b] = Softmax().fit(X, t[h].to_numpy()[a]).predict(Z)
        lm = fit(text[a & latin], t.language_type.to_numpy()[a & latin], top=3000)
        guess["language_type"][b] = language(text[b], lm)
    result = {"new_phrases": {h: scores(t[h], guess[h], HEADS.get(h)) for h in guess}}
    common = {h: float(t[h].value_counts(normalize=True).iloc[0]) for h in guess}

    # 2. real topics: simulated training only, then with the other real examples added
    rt, ry = named.text.to_numpy(), named.topic.to_numpy()
    v, m = fit(text, t.topic.to_numpy())
    result["real_topics_sim_only"] = scores(ry, m.predict(v.transform(rt)), TOPICS)
    part, mixed = r.permutation(len(rt)) % 5, np.empty(len(rt), dtype=object)
    for f in range(5):
        a = part != f
        v, m = fit(np.r_[text, rt[a]], np.r_[t.topic, ry[a]], np.r_[np.ones(len(text)), np.full(a.sum(), 15.0)])
        mixed[~a] = m.predict(v.transform(rt[~a]))
    result["real_topics"] = scores(ry, mixed, TOPICS)
    result["real_common"] = float(named.topic.value_counts(normalize=True).iloc[0])
    result["real_confusion"] = pd.crosstab(pd.Categorical(ry, TOPICS), pd.Categorical(mixed, TOPICS), dropna=False).to_numpy().tolist()

    # 3. real sentiment
    v, m = fit(text, t.sentiment.to_numpy())
    result["real_sentiment_sim_only"] = scores(test.sentiment, m.predict(v.transform(test.text)), HEADS["sentiment"])
    v, m = fit(np.r_[text, train.text], np.r_[t.sentiment, train.sentiment], top=12000)
    result["real_sentiment"] = scores(test.sentiment, m.predict(v.transform(test.text)), HEADS["sentiment"])
    result["real_sentiment_common"] = float(test.sentiment.value_counts(normalize=True).iloc[0])
    result.update(common=common, n=dict(simulated=len(c), real=len(rest), real_test=len(test), named=len(named)))
    # what real shoppers on the labelled dress page asked (rows 18160 to 18363 of the real data)
    page = named[(named.index >= 18160) & (named.index <= 18363) & (named.topic != "Other")]
    result["real_page"] = dict(n=len(page), share=page.topic.value_counts(normalize=True).round(4).to_dict())

    # final model for the web app: all simulated comments plus the hand-labelled real ones
    all_text = np.r_[text, rt]
    w = np.r_[np.ones(len(text)), np.full(len(rt), 15.0)]
    v = Tfidf(5000)
    X = v.fit(all_text)
    app = dict(vocab=list(v.vocab), idf=np.round(v.idf, 3).tolist(), heads={})
    ys = dict(topic=np.r_[t.topic, ry], sentiment=np.r_[t.sentiment, named.sentiment])
    for h, y in ys.items():
        app["heads"][h] = Softmax().fit(X, y, w)
    app["heads"]["purchase_intent"] = Softmax().fit(X[:len(text)], t.purchase_intent.to_numpy())
    ok = np.r_[latin, np.ones(len(rt), bool)]
    app["heads"]["language_type"] = Softmax().fit(X[ok], np.r_[t.language_type, np.full(len(rt), "Roman Urdu")][ok], w[ok])
    check = r.choice(len(text), 300, replace=False)
    app["check"] = [dict(text=str(text[i]), topic=str(p)) for i, p in zip(check, app["heads"]["topic"].predict(X[check]))]
    app["heads"] = {h: dict(classes=[str(k) for k in m.classes], b=np.round(m.b, 3).tolist(),
                            W=np.round(m.W * 100).astype(int).tolist()) for h, m in app["heads"].items()}
    json.dump(app, open(os.path.join(HERE, "results", "model.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    json.dump(result, open(os.path.join(HERE, "results", "accuracy.json"), "w"), indent=1)
    out = c.drop(columns="record_type")
    for h in guess:
        out[h] = guess[h]
    out[["comment_id", "post_id", "commenter_id", "comment_text", "language_type", "topic", "sentiment",
         "purchase_intent"]].assign(record_type="SIMULATED").to_csv(os.path.join(DATA, "comments_labelled.csv"), index=False)

    print(f"\n{'Test':<44}{'Accuracy':>9}{'Macro-F1':>10}{'Always guess the commonest':>29}")
    def line(name, s, base):
        print(f"{name:<44}{s['accuracy']:>9.1%}{s['macro_f1']:>10.3f}{base:>29.1%}")
    for h, s in result["new_phrases"].items():
        line("New phrases: " + h.replace("_", " "), s, common[h])
    line("Real comments: topic, simulated training", result["real_topics_sim_only"], result["real_common"])
    line("Real comments: topic, real examples added", result["real_topics"], result["real_common"])
    line("Real comments: sentiment, simulated training", result["real_sentiment_sim_only"], result["real_sentiment_common"])
    line("Real comments: sentiment, real training", result["real_sentiment"], result["real_sentiment_common"])


if __name__ == "__main__":
    main()
