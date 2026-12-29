"""Automated tests.   Run:  python -m pytest tests -v"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from discover import adjust, expected, median_ci, rate_ci  # noqa: E402
from make_data import TOPICS, make_posts  # noqa: E402
from models import Softmax, Tfidf, ideas, kmeans, norm, rand_index, scores  # noqa: E402
from next_steps import per_group  # noqa: E402

R = os.path.join(HERE, "results")


def result(name):
    with open(os.path.join(R, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def posts():
    return pd.read_csv(os.path.join(HERE, "data", "posts.csv"))


@pytest.fixture(scope="session")
def labelled():
    return pd.read_csv(os.path.join(HERE, "data", "comments_labelled.csv"))


def test_table_a_has_the_fields_in_the_brief(posts):
    want = ["post_id", "brand", "platform", "campaign", "content_type", "product_category", "likes",
            "comments_count", "shares", "views", "days_since_post"]
    assert list(posts)[:11] == want and 2000 <= len(posts) <= 5000


def test_table_b_has_the_fields_in_the_brief(labelled):
    assert {"post_id", "comment_text", "language_type", "topic", "sentiment", "purchase_intent"} <= set(labelled)
    assert set(labelled.topic) == set(TOPICS)


def test_every_row_is_marked_simulated(posts, labelled):
    assert (posts.record_type == "SIMULATED").all() and (labelled.record_type == "SIMULATED").all()


def test_missing_values_stay_missing(posts):
    assert posts.shares.isna().any() and posts.views.isna().any() and not posts.likes.isna().any()


def test_every_comment_belongs_to_a_post(posts, labelled):
    assert labelled.post_id.isin(posts.post_id).all() and labelled.comment_id.is_unique


def test_no_post_has_more_comments_than_its_count(posts, labelled):
    held = posts.post_id.map(labelled.post_id.value_counts()).fillna(0)
    assert (held <= posts.comments_count).all()


def test_same_seed_gives_same_data(posts):
    again, _ = make_posts(np.random.default_rng(2026))
    assert (again.likes.to_numpy() == posts.likes.to_numpy()).all()


def test_text_cleaning():
    assert norm("Priceeee PLEASE??? 4990") == ["pricee", "please", "?", "?", "0"]
    assert norm("قيمت") == ["قیمت"]


def test_shopping_words_in_three_languages():
    assert "price" in ideas("qeemat") and "price" in ideas("price") and "price" in ideas("قیمت")
    assert "delivery" in ideas("delivered") and ideas("zzz") == []


def test_classifier_learns_a_simple_rule():
    text = ["price please", "price kya", "nice dress", "nice suit"] * 5
    v = Tfidf(200, 1)
    m = Softmax(0.1).fit(v.fit(text), np.array(["a", "a", "b", "b"] * 5))
    assert list(m.predict(v.transform(["price", "nice"]))) == ["a", "b"]


def test_scores_by_hand():
    s = scores(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert s["accuracy"] == 0.75 and abs(s["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-9


def test_clusters_find_clear_groups():
    r = np.random.default_rng(0)
    X = np.vstack([r.normal(m, .1, (50, 2)) for m in (0, 3, 6)])
    assert rand_index(kmeans(X, 3)[0], np.repeat([0, 1, 2], 50)) == 1


def test_false_alarm_correction_matches_a_known_example():
    assert np.allclose(adjust([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02])


def test_intervals():
    m, lo, hi = median_ci(range(1, 102))
    assert m == 51 and lo < 51 < hi
    p, lo, hi = rate_ci(50, 100)
    assert p == .5 and abs(lo - .404) < .001 and abs(hi - .596) < .001


def test_extreme_post_does_not_move_the_expected_level(posts):
    d = posts.head(600).copy()
    a, _ = expected(d, d.likes, ["brand", "platform"])
    d.loc[d.index[0], "likes"] = 10 ** 8
    b, _ = expected(d, d.likes, ["brand", "platform"])
    assert np.abs(a[1:] - b[1:]).max() < 0.05 and b[0] > 5


def test_sample_size_formula():
    assert 1000 <= per_group(.10, .14) <= 1060 and per_group(.10, .11) > per_group(.10, .14)


def test_better_than_guessing():
    a = result("accuracy.json")
    assert a["real_topics"]["accuracy"] > 3 * a["real_common"]
    assert a["real_sentiment"]["accuracy"] > a["real_sentiment_common"] + .1


def test_planted_patterns_are_found():
    t = pd.read_csv(os.path.join(R, "triggers.csv"))
    top = lambda by, topic: t[(t.by == by) & (t.topic == topic)].sort_values("lift").iloc[-1]   # noqa: E731
    assert top("brand", "Delivery")["name"] == "Brand C" and top("brand", "Size")["name"] == "Brand B"
    assert top("content_type", "Price")["name"] == "Product photo" and top("content_type", "Discount")["name"] == "Sale announcement"


def test_few_false_alarms_on_unusual_posts():
    c = result("check.json")
    assert c["precision"] >= .85 and all(f["precision"] >= .85 for f in c["fresh"])


def test_brand_c_is_told_to_fix_delivery():
    plan = next(p for p in result("next_steps.json") if p["brand"] == "Brand C")
    assert any(c["title"].startswith("Fix delivery") for c in plan["cards"][:4])


def test_every_step_has_evidence_and_a_test():
    assert all(c["found"] and c["do"] and c["test"] for p in result("next_steps.json") for c in p["cards"])


def test_web_app_reads_comments_like_python():
    sync = pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
    checks = result("model.json")["check"]
    brief = {"Price please?": "Price", "Is this available in Karachi?": "Availability", "Very beautiful dress!": "Praise", "Price bohat zyada hai.": "Price",
             "Delivery kitne din mein hogi?": "Delivery", "Any discount on this suit?": "Discount", "Ordered last week, still waiting.": "Delivery",
             "Inbox me details send kar dein.": "Purchase interest"}
    with sync.sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        page.goto("file://" + os.path.join(HERE, "index.html"))
        got = page.evaluate("t => t.map(x => read(x).topic)", [c["text"] for c in checks] + list(brief))
        b.close()
    assert got == [c["topic"] for c in checks] + list(brief.values())
