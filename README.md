# Audience Discovery Engine (Big Data Project 3)

Pakistani clothing brands get thousands of comments in English, Roman Urdu and Urdu.
This project groups similar customers, finds unusual posts and suggests what the
marketing team should do next.

**Open the web app:** https://ali-ahmad-ai.github.io/big-data-project-3-audience-discovery-engine/

**The posts and comments are simulated.** Brand A to Brand E are invented.

![Needs page](screenshots/app_needs.png)

| Question | Page in the app | Code |
|---|---|---|
| Which content attracts attention? | Content | `src/discover.py` |
| What does the audience want? | Needs | `src/read_comments.py`, `src/models.py` |
| Which posts are unusual? | Unusual posts | `src/discover.py` |
| Which audience needs should the brand address? | Audience | `src/discover.py` |
| What should the team do next? | Next steps | `src/next_steps.py` |

You can also paste your own comments on the **Try it** page. They stay in your browser.

## Run it

    pip install -r requirements.txt
    playwright install chromium
    python run_all.py

`Project_Report.pdf` explains the method, the accuracy and the limits.

## Data

- `data/posts.csv` is Table A and `data/comments_labelled.csv` is Table B. Every row is marked `SIMULATED`.
- `data/truth_*.csv` holds the hidden answers. Only the accuracy checks read them.
- The comment reader is tested on the real [Roman Urdu Data Set](https://github.com/Smat26/Roman-Urdu-Dataset)
  (Zareen Sharf, GPL-3.0). The code downloads it. Its text is not stored here.

Built with the help of an AI assistant (Claude).
