"""Text features and models, written with NumPy and SciPy so every step can be read.

norm() and pieces() are repeated in app_template.html (JavaScript). A test checks
that the web app and this file give the same answer.
"""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp

URDU = re.compile(r"[\u0600-\u06ff]")


def norm(text):
    t = str(text).lower().replace("ي", "ی").replace("ك", "ک")
    t = re.sub(r"[^a-z0-9?%\u0600-\u06ff]+", " ", t)
    t = re.sub(r"([a-z\u0600-\u06ff?])\1{2,}", r"\1\1", t)
    t = re.sub(r"[0-9]+", "0", t)
    return re.sub(r"([?؟%])", r" \1 ", t).split()


# Shopping words in three languages. A word that starts with an entry adds that idea
# to the comment, so new wording such as "rate batao" is still linked to price.
IDEAS = {
    "price": "price prise qeemat qemat qimat keemat rate cost charges kitne kitny kitnay kitna expensive overpriced mehng mehang sast cheap worth pese paise paisay rupay rupees pkr how_much قیمت ریٹ مہنگ سست کتنے",
    "discount": "discount sale off offer promo code percent riayat coupon flat deal رعایت سیل آف آفر ڈسکاؤنٹ",
    "delivery": "deliver dilivery delivry parcel ship shipping courier rider tracking track cod arriv receiv received waiting pohanch dispatch wapas late din days ڈیلیور پارسل کیش دن",
    "stock": "available avail stock restock sold color colour colors colours rang dastiyab khatam black white red blue green pink yellow دستیاب رنگ اسٹاک سٹاک کالے سفید لال نیلے سبز گلابی پیلے",
    "size": "size saiz sizes medium large small xl plus length tight chota bari chart waist bach kids saal سائز لمبائی میڈیم لارج سمال",
    "fabric": "fabric stuff stuf quality qualty kwality kapra kapre kapray cloth lawn cotton stitch silai sila embroid karhai print dupatta dhulai wash fade thin patla material fake کپڑ کوالٹی لان سلا دھلائی",
    "buy": "want need order oder book chahiye chahye chaiye chahy lena leni mangwa cart inbox details buy take placed چاہیے آرڈر انباکس لینا",
    "store": "shop store outlet dukan address adres location whatsapp watsap number contact phone branch mall market reply jawab message helpline timings دکان پتہ واٹس نمبر",
    "nice": "beautiful pretty gorgeous love loved stunning elegant amazing wow awesome khoobsurat khubsurat pyar pyara pyari zabardast lajawab kamal mashaallah best nice great excellent acha achi behtareen favourite خوبصورت پیار ماشاءاللہ زبردست کمال اچھ",
    "bad": "worst bad poor waste wrong disappoint bakwas kharab ghatiya ghalat galat dhoka boring never nobody annoying fake loot zaya dhokha fraud خراب غلط بیکار",
    "person": "model song gana follow page dekho hahaha haha sana ammi friend match mausam morning first ماڈل موسم امی ثنا",
}
IDEA_OF = sorted(((w, k) for k, v in IDEAS.items() for w in v.split()), key=lambda x: (-len(x[0]), x[0], x[1]))


@lru_cache(maxsize=None)
def ideas(word):
    """Short entries must match the whole word. Entries of 4 letters or more match the start."""
    return sorted({k for w, k in IDEA_OF if word == w or (len(w) > 3 and word.startswith(w))})


def pieces(text):
    """Words, word pairs, ideas, and 2 to 4 letter pieces, which survive spelling changes."""
    w = norm(text)
    out = ["w:" + a for a in w] + ["p:" + a + " " + b for a, b in zip(w, w[1:])]
    for a in w:
        out += ["c:" + k for k in ideas(a)]
        s = "_" + a + "_"
        out += [s[i:i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)]
    return Counter(out)


class Tfidf:
    def __init__(self, top=6000, least=3):
        self.top, self.least = top, least

    def fit(self, texts):
        df = Counter()
        docs = [pieces(t) for t in texts]
        for d in docs:
            df.update(d.keys())
        keep = sorted((k for k, v in df.items() if v >= self.least), key=lambda k: (-df[k], k))[:self.top]
        self.vocab = {k: i for i, k in enumerate(keep)}
        self.idf = np.log((1 + len(docs)) / (1 + np.array([df[k] for k in keep]))) + 1
        return self._matrix(docs)

    def transform(self, texts):
        return self._matrix([pieces(t) for t in texts])

    def _matrix(self, docs):
        r, c, v = [], [], []
        for i, d in enumerate(docs):
            for k, n in d.items():
                j = self.vocab.get(k)
                if j is not None:
                    r.append(i), c.append(j), v.append((1 + np.log(n)) * self.idf[j] * (2.5 if k[:2] == "c:" else 1))
        X = sparse.csr_matrix((v, (r, c)), shape=(len(docs), len(self.vocab)))
        size = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        return sparse.diags(1 / np.maximum(size, 1e-9)) @ X


class Softmax:
    """Multinomial logistic regression with an L2 penalty."""

    def __init__(self, penalty=2.0):
        self.penalty = penalty

    def fit(self, X, y, weight=None):
        self.classes = sorted(set(y))
        k, (n, m) = len(self.classes), X.shape
        t = np.array([self.classes.index(v) for v in y])
        counts = np.bincount(t, minlength=k)
        w = (n / (k * counts))[t] ** 0.5                      # help the small classes
        w = w if weight is None else w * weight
        w = w / w.mean()
        Y = np.zeros((n, k))
        Y[np.arange(n), t] = 1

        def loss(flat):
            W, b = flat[:m * k].reshape(m, k), flat[m * k:]
            z = X @ W + b
            lp = z - logsumexp(z, axis=1, keepdims=True)
            g = (np.exp(lp) - Y) * w[:, None]
            return (-(w * lp[np.arange(n), t]).sum() + self.penalty / 2 * (W ** 2).sum(),
                    np.r_[(X.T @ g + self.penalty * W).ravel(), g.sum(axis=0)])

        s = minimize(loss, np.zeros((m + 1) * k), jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x
        self.W, self.b = s[:m * k].reshape(m, k), s[m * k:]
        return self

    def predict(self, X):
        return np.array(self.classes, dtype=object)[np.argmax(X @ self.W + self.b, axis=1)]


def scores(truth, guess, names=None):
    """Accuracy, macro-F1 and one row per class."""
    truth, guess = np.asarray(truth), np.asarray(guess)
    rows = []
    for c in names or sorted(set(truth)):
        tp = ((truth == c) & (guess == c)).sum()
        p, r = tp / max((guess == c).sum(), 1), tp / max((truth == c).sum(), 1)
        rows.append(dict(name=c, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), n=int((truth == c).sum())))
    return dict(accuracy=float((truth == guess).mean()), macro_f1=float(np.mean([r["f1"] for r in rows if r["n"]])), rows=rows)


def kmeans(X, k, seed=0, starts=10):
    r, best = np.random.default_rng(seed), None
    for _ in range(starts):
        C = X[[r.integers(len(X))]]
        for _ in range(k - 1):                                # k-means++ start
            d = ((X[:, None] - C[None]) ** 2).sum(-1).min(1)
            C = np.vstack([C, X[r.choice(len(X), p=d / d.sum())]])
        for _ in range(100):
            lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(new, C):
                break
            C = new
        cost = ((X - C[lab]) ** 2).sum()
        if best is None or cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]


def silhouette(X, lab, sample=1500, seed=0):
    i = np.random.default_rng(seed).permutation(len(X))[:sample]
    D = np.sqrt(((X[i][:, None] - X[i][None]) ** 2).sum(-1))
    L, out = lab[i], []
    for n in range(len(i)):
        same = L == L[n]
        if same.sum() > 1:
            a = D[n, same].sum() / (same.sum() - 1)
            b = min(D[n, L == c].mean() for c in set(L) if c != L[n])
            out.append((b - a) / max(a, b))
    return float(np.mean(out))


def rand_index(a, b):
    """Adjusted Rand index: 0 = no better than chance, 1 = identical groups."""
    t = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    M = np.zeros((t[0].max() + 1, t[1].max() + 1))
    np.add.at(M, t, 1)
    c = lambda x: (x * (x - 1) / 2).sum()                     # noqa: E731
    e = c(M.sum(0)) * c(M.sum(1)) / c(np.array([len(a)]))
    return float((c(M) - e) / ((c(M.sum(0)) + c(M.sum(1))) / 2 - e))
