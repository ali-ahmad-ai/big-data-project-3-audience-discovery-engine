"""Build Project_Report.docx from the files in results/ and screenshots/."""
import json
import os

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from make_data import HERE

NAME = "big-data-project-3-audience-discovery-engine"
REPO, APP = "https://github.com/ali-ahmad-ai/" + NAME, f"https://ali-ahmad-ai.github.io/{NAME}/"
R = os.path.join(HERE, "results")


def j(name):
    with open(os.path.join(R, name), encoding="utf-8") as f:
        return json.load(f)


ac, ck, au, odd, plans = (j(f + ".json") for f in ("accuracy", "check", "audience", "unusual", "next_steps"))
ct, tr = pd.read_csv(os.path.join(R, "content.csv")), pd.read_csv(os.path.join(R, "triggers.csv"))
posts = pd.read_csv(os.path.join(HERE, "data", "posts.csv"))
com = pd.read_csv(os.path.join(HERE, "data", "comments_labelled.csv"))

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Inches(8.27), Inches(11.69)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
for style, size in [("Normal", 11), ("Title", 24), ("Heading 1", 15), ("Heading 2", 12)]:
    f = doc.styles[style].font
    f.name, f.size, f.color.rgb = "Calibri", Pt(size), RGBColor(0x1C, 0x24, 0x30)
    rf = doc.styles[style].element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(qn("w:" + a), None)
doc.styles["Normal"].paragraph_format.space_after = Pt(8)
FIG = [0]


def para(text, style=None):
    return doc.add_paragraph(text, style)


def h(text, level=1):
    doc.add_heading(text, level)


def points(*items, style="List Bullet"):
    for t in items:
        para(t, style)


def link(label, url):
    q = doc.add_paragraph(label)
    q.paragraph_format.space_after = Pt(3)
    a = OxmlElement("w:hyperlink")
    a.set(qn("r:id"), doc.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
    run = q.add_run(url)
    run.font.color.rgb, run.underline, run.font.size = RGBColor(0x0B, 0x5C, 0x9E), True, Pt(10)
    a.append(run._r)
    q._p.append(a)


def table(head, rows, widths, text=()):
    t = doc.add_table(rows=0, cols=len(head), style="Table Grid")
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Inches(w)
    for n, row in enumerate([head] + rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Inches(widths[i])
            q = cells[i].paragraphs[0]
            q.paragraph_format.space_after = q.paragraph_format.space_before = Pt(2)
            q.paragraph_format.keep_with_next = n < len(rows)
            run = q.add_run(str(v))
            run.font.size, run.bold = Pt(10), n == 0
            if i and i not in text:
                q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if n == 0:
                sh = OxmlElement("w:shd")
                for k, val in (("val", "clear"), ("color", "auto"), ("fill", "DCEFE7")):
                    sh.set(qn("w:" + k), val)
                cells[i]._tc.get_or_add_tcPr().append(sh)
        pr = t.rows[-1]._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if n == 0:
            pr.append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def picture(name, caption, width=6.1):
    path = os.path.join(HERE, "screenshots", name + ".png")
    if os.path.exists(path):
        q = doc.add_paragraph()
        q.paragraph_format.keep_with_next = True
        q.add_run().add_picture(path, width=Inches(width))
        FIG[0] += 1
        r = para(f"Figure {FIG[0]}. {caption}").runs[0]
        r.italic, r.font.size = True, Pt(10)


pc = lambda v, d=0: f"{v:.{d}%}"                              # noqa: E731
types = ct[ct.by == "content_type"].reset_index(drop=True)
best, worst = types.iloc[0], types.iloc[-1]
share = com.topic.value_counts(normalize=True)
page = ac["real_page"]
nt, rt, rs = ac["new_phrases"]["topic"], ac["real_topics"], ac["real_sentiment"]
fr = ck["fresh"]

doc.add_paragraph("Audience Discovery Engine", "Title")
para("Project 3: finding audience segments and campaign opportunities for Pakistani lawn suit brands")
para("Name: Ali Ahmad     Roll no.: F2023376095     Date: 29 December 2026")
link("Web app: ", APP)
link("Code: ", REPO)

h("1. Summary")
para("Pakistani clothing brands receive thousands of comments in English, Roman Urdu and Urdu. This project reads those comments, groups similar "
     "customers, finds unusual posts and turns the results into marketing actions. The result is a web app with one page for each of the five questions in the brief.")
points(f"Content: {best['name'].lower()}s attract {best['index']:.2f} times the expected attention and {worst['name'].lower()}s {worst['index']:.2f}.",
       f"Needs: the most common topics are {share.index[0].lower()} ({pc(share.iloc[0])}) and {share.index[1].lower()} ({pc(share.iloc[1])}).",
       f"Unusual posts: {len(odd)} of {len(posts):,} posts need a closer look.",
       f"Audience: {au['people']:,} regular commenters form {au['chosen']} groups, such as discount-focused commenters and delivery-concerned shoppers.",
       f"Next steps: {len(plans[0]['cards'])} actions for all brands together, and a separate plan for each brand.")
para(f"The posts and comments are simulated, as the brief allows, so these are not findings about real brands. The comment reader was also tested on real "
     f"Roman Urdu comments. It named the topic correctly for {pc(rt['accuracy'])} of {ac['n']['named']} real shopping comments.")

h("Requirements checklist", 2)
table(["Requirement in the brief", "Where", "Status"], [
    ["Small web application", "Web app link above", "Done"], ["1. Which content attracts attention?", "Section 4", "Done"],
    ["2. What does the audience want?", "Section 5", "Done"], ["3. Which marketing patterns are unusual?", "Section 6", "Done"],
    ["4. Which audience needs should the brand address?", "Section 7", "Done"], ["5. What should the team do next?", "Section 8", "Done"],
    ["Table A and Table B with all fields", "Section 2", "Done"], ["2,000 to 5,000 posts and their comments", "Section 2", f"{len(posts):,} posts, {len(com):,} comments"],
    ["One product category", "Section 2", "Lawn suits"], ["Real and simulated records kept apart", "Section 2", "Done"]], [3.3, 1.4, 1.55], (1, 2))

h("2. Data")
para("Public access to comments on Instagram, TikTok and Facebook is limited, and the brief asks us to follow platform rules. No comments were collected from "
     "real brand pages. The project uses two separate kinds of data.")
table(["Data", "Kind", "Use"], [
    [f"{len(posts):,} posts and {len(com):,} comments for Brand A to Brand E", "Simulated", "All charts, groups and actions"],
    [f"{ac['n']['real']:,} comments from the Roman Urdu Data Set", "Real, public", "Testing sentiment"],
    [f"{ac['n']['named']} shopping comments chosen from it", "Real, labelled for this project", "Testing topics"]], [3.0, 1.45, 1.8], (1, 2))
para("Every simulated row has record_type = SIMULATED. Shares and views are left empty when they are not available. They are never replaced with 0. The simulation "
     "contains known patterns, for example slow delivery at Brand C. They are used only to check whether the engine can find them.")
h("Fields", 2)
table(["Table", "File", "Fields"], [
    ["A. Posts", "data/posts.csv", ", ".join(list(posts)[:11])],
    ["B. Comments", "data/comments_labelled.csv", "post_id, comment_text, language_type, topic, sentiment, purchase_intent"]], [1.1, 1.9, 3.25], (1, 2))
para("Table A also stores source_url, collection_date and record_type. The source URL is empty because simulated posts have no web page.")
h("Source of the real comments", 2)
table(["Item", "Detail"], [
    ["Data set", "Roman Urdu Data Set, compiled by Zareen Sharf"], ["Source URL", "https://github.com/Smat26/Roman-Urdu-Dataset"],
    ["Version", "Commit 762ba24"], ["Collection date", "Downloaded on 29 December 2026"], ["Reuse permission", "GPL-3.0 licence"],
    ["Storage", "The code downloads it. Its text is not copied into this project's repository."]], [1.5, 4.75], (1,))
h("Other sources in the brief", 2)
para("The fashion brand paper, the e-commerce order data and the fashion catalogue were not used. The order data has no social media comments, and I could not confirm the reuse terms of these sources.")
picture("1_data", "Output of the data step.", 5.2)

h("3. Reading the comments")
para("The engine gives each comment a language, topic, sentiment and purchase intent. It works in three steps:")
points("Clean the text. Small letters, repeated letters and numbers are made the same.",
       "Break it into words, word pairs and pieces of 2 to 4 letters. Pieces help with different spellings, such as bohat, bht and buhat. A list of shopping words in three languages links words like qeemat, rate and price.",
       "Choose the label with multinomial logistic regression, written with NumPy and SciPy.", style="List Number")
para("Each test uses text that was kept out of training. The last column shows the result of always guessing the most common label.")
rows = [["Simulated, new phrases: " + k.replace("_", " "), pc(v["accuracy"]), f"{v['macro_f1']:.2f}", pc(ac["common"][k])] for k, v in ac["new_phrases"].items()]
rows += [["Real comments: topic", pc(rt["accuracy"]), f"{rt['macro_f1']:.2f}", pc(ac["real_common"])],
         ["Real comments: sentiment", pc(rs["accuracy"]), f"{rs['macro_f1']:.2f}", pc(ac["real_sentiment_common"])]]
table(["Test", "Accuracy", "Macro-F1", "Always guess"], rows, [3.3, 0.95, 0.95, 1.05])
para(f"Trained on simulated comments only, the reader gets {pc(ac['real_topics_sim_only']['accuracy'])} of the real topics right. Adding other real examples raises this to "
     f"{pc(rt['accuracy'])}. Sentiment on real comments is harder: the real data also covers politics, sport and news, and simulated training alone "
     f"reaches only {pc(ac['real_sentiment_sim_only']['accuracy'])}.")
picture("2_reading", "Output of the reading step.", 6.2)

h("4. Which content attracts attention?")
para("Large brands and older posts have more likes, so raw counts are not a fair comparison. The attention index compares likes plus comments with the level expected for the "
     "same brand, platform, campaign and post age. The value 1.00 means as expected.")
table(["Content type", "Posts", "Attention index", "95% range", "Shares index"],
      [[r["name"], r.posts, f"{r['index']:.2f}", f"{r.low:.2f} to {r.high:.2f}", f"{r.shares:.2f}"] for _, r in types.iterrows()], [1.7, 0.8, 1.3, 1.3, 1.15])
top_share = types.sort_values("shares").iloc[-1]
para(f"{top_share['name']}s are not the best for likes, but they are shared {top_share.shares:.2f} times as much as expected. They are the better choice for reaching new people.")
picture("app_content", "Content page of the web app.", 5.3)

h("5. What does the audience want?")
neg = com.assign(n=com.sentiment == "Negative").groupby("topic").n.mean()
table(["Topic", "Share of comments", "Complaints within topic"], [[t, pc(v, 1), pc(neg[t])] for t, v in share.items()], [2.3, 1.7, 1.9])
x = tr[(tr.by == "content_type") & (tr.p < .05)].sort_values("lift", ascending=False).head(3)
para("Content also changes the questions. " + " ".join(f"{r.topic} comments are {r.lift:.1f} times as common on {r['name'].lower()}s." for _, r in x.iterrows()))
para(f"The real comments show a need that is not in the brief. On a dress page in the real data, {pc(page['share']['Store & contact'])} of {page['n']} labelled comments asked where the shop is "
     f"or how to contact it. For this reason, Store & contact is a separate topic.")
picture("app_needs", "Needs page of the web app.", 5.6)

h("6. Which patterns are unusual?")
para("Each post is compared with similar posts: same brand, platform, campaign, content type and age. The engine checks likes, comments, shares, views, comments per like and shares per like. "
     "It also checks whether one topic or complaint is much more common than usual. The Benjamini-Hochberg method limits false alarms.")
table(["Post", "Brand and type", "Why it is unusual"], [[r["post_id"], f"{r['brand']}, {r['content_type']}", "; ".join(w["text"] for w in r["why"][:2])] for r in
      [odd[0], next(r for r in odd if "delivery" in r["why"][0]["text"].lower()), next(r for r in odd if r["why"][0]["signal"].startswith("Shares") and r["why"][0]["ratio"] > 1)]], [0.8, 1.9, 3.55], (1, 2))
para(f"To test the method, {ck['planted']} unusual posts were hidden in the data. The engine flagged {ck['found']} posts and {ck['correct']} were hidden cases. It found {pc(ck['recall'])} of them, and "
     f"{pc(ck['precision'])} of its flags were correct. On three new data sets it found {pc(min(f['recall'] for f in fr))} to {pc(max(f['recall'] for f in fr))}, with at least {pc(min(f['precision'] for f in fr))} correct flags.")
picture("app_unusual", "Unusual posts page of the web app.", 5.7)

h("7. Which audience needs should the brand address?")
para(f"People with {au['least']} or more comments were grouped with k-means by the share of each topic in their comments. The computer tried 3 to 9 groups. The choice was the largest number that "
     f"separates people nearly as well as the best option and appears again when the people are resampled. This gave {au['chosen']} groups.")
table(["Group", "People", "Main topics", "Ready to buy", "Negative"], [[g["name"], f"{g['people']:,} ({pc(g['share'])})", ", ".join(f"{t} {pc(v)}" for t, v in sorted(g["topics"].items(), key=lambda x: -x[1])[:2]),
      pc(g["ready"]), pc(g["negative"])] for g in au["groups"]], [1.75, 1.05, 1.9, 0.8, 0.75], (2,))
para(f"The groups match the hidden groups for {pc(ck['purity'])} of people. Guessing the largest group would match {pc(ck['biggest'])}. The groups overlap, because most people ask about more than one thing.")
picture("app_audience", "Audience page of the web app.", 5.5)

h("8. What should the marketing team do next?")
para("An action appears only when the data supports it. Each one has evidence, an owner and a test. These are the first six for all brands together.")
table(["Action", "Evidence"], [[f"{i}. {c['title']}", c["found"]] for i, c in enumerate(plans[0]["cards"][:6], 1)], [2.15, 4.1], (1,))
para("Each brand also has its own plan. These needs stand out against the other brands:")
special = ("Fix delivery", "Add a size", "Answer quality", "Make the shops")
points(*[f"{p['brand']}: {c['title'][0].lower() + c['title'][1:]}. {c['found']}" for p in plans[1:] for c in p["cards"] if c["title"].startswith(special)])
picture("app_brand_c", "Plan for Brand C.")

h("9. Try your own comments")
para("On the Try it page, anyone can paste comments or open a CSV file. The browser reads them with the same model. Nothing is sent to a server.")
picture("app_try", "The eight comments from the brief and one in Urdu.", 5.3)

h("10. Testing")
para("Automated tests check the data fields, the formulas, the models, the planted patterns and the web app. One test compares the web app with the Python code on 300 comments and on the eight examples in the brief.")
picture("5_tests", "Output of the test run.", 5.5)

h("11. Limitations")
points("The brands and figures are simulated. The project shows that the method works, not what a real brand should do.",
       "The phrases and the shopping word list have the same author, so the results on simulated comments are optimistic. The results on real comments are the better guide.",
       f"The real topic test has only {ac['n']['named']} comments. An AI assistant drafted the labels, and a person should check them.",
       "Purchase intent was not tested on real comments.",
       "Attention is not the same as sales. The links found are not proof of cause, so every action comes with a test.")
h("12. Conclusion")
para("The engine turns mixed-language comments into clear groups, warnings and actions. Real comments can already be read on the Try it page. A full run for a real brand would "
     "replace the simulated files with data that the brand is allowed to export, and skip the checks that need hidden answers.")
h("How to run it", 2)
para("Install the packages with pip install -r requirements.txt and playwright install chromium. Then run python run_all.py. The web app is the file index.html.")
h("AI use", 2)
para("This project was built with the help of an AI assistant (Claude), including the code, the simulated phrases, the draft labels and this report.")

foot = s.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    run = foot.add_run()
    el = OxmlElement("w:fldChar" if kind else "w:instrText")
    if kind:
        el.set(qn("w:fldCharType"), kind)
    else:
        el.text = text
    run._r.append(el)
doc.save(os.path.join(HERE, "Project_Report.docx"))
print("Saved Project_Report.docx")
