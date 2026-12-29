"""Build index.html, the web application. One file, no server and no internet needed."""
import json
import os

import pandas as pd

from discover import DATA, HERE, load
from make_data import BRANDS, CAMPAIGNS, CONTENT, PLATFORMS, SENT, TOPICS
from models import IDEA_OF


def build():
    R = os.path.join(HERE, "results")
    j = lambda f: json.load(open(os.path.join(R, f), encoding="utf-8"))   # noqa: E731
    p = pd.read_csv(os.path.join(R, "posts_scored.csv"))
    _, c = load()
    lists = dict(brand=list(BRANDS), platform=list(PLATFORMS), content_type=list(CONTENT), campaign=list(CAMPAIGNS))
    code = {k: p[k].map({v: i for i, v in enumerate(vs)}) for k, vs in lists.items()}
    cols = ["index", "i_likes", "i_comments", "i_shares", "i_views", "c_index"]
    posts = [[int(code[k][i]) for k in lists] + [None if pd.isna(v) else round(float(v), 2) for v in row]
             for i, row in enumerate(p[cols].to_numpy())]
    d = c.merge(pd.DataFrame(code).assign(post_id=p.post_id), on="post_id")
    d["t"], d["s"] = d.topic.map(TOPICS.index), d.sentiment.map(list(SENT.values()).index)
    cube = d.groupby([*lists, "t", "s"]).size().reset_index().astype(int).to_numpy().tolist()
    ex = {t: d[(d.topic == t)].comment_text.drop_duplicates().sample(5, random_state=1).tolist() for t in TOPICS}
    ac = j("accuracy.json")
    ac.pop("real_confusion")
    model = j("model.json")
    model["ideas"] = IDEA_OF
    data = dict(lists=lists, topics=TOPICS, posts=posts, cube=cube, examples=ex, mentions=pd.read_csv(os.path.join(R, "mentions.csv")).to_dict("records"),
                unusual=j("unusual.json"), audience=j("audience.json"), steps=j("next_steps.json"), accuracy=ac, check=j("check.json"), model=model,
                totals=dict(posts=len(p), comments=len(c), people=int(c.commenter_id.nunique())))
    page = open(os.path.join(HERE, "src", "app_template.html"), encoding="utf-8").read()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("/*DATA*/null", text))
    print(f"Saved index.html ({os.path.getsize(os.path.join(HERE, 'index.html')) / 1e3:.0f} KB)")


if __name__ == "__main__":
    build()
