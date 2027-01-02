# When do I ask AI about each course?

[![tests](https://github.com/elifelifs/dsa210-project/actions/workflows/tests.yml/badge.svg)](https://github.com/elifelifs/dsa210-project/actions/workflows/tests.yml)

**DSA 210 – Introduction to Data Science, Fall 2026–27 · Elif Sena Akşit**

This project links my own Claude and ChatGPT chat history to my calendar. Each conversation is labelled with the course it is about, and the timing of those messages is compared with my exams, presentations, deadlines and meetings. The question: *does my AI use for a course follow that course's calendar?*

## Key findings

- **Yes, it follows the exam calendar.** In the 48 hours before an exam I send about **10×** my usual number of messages about that course (Holm-corrected p = 0.0025). This holds for all 9 exams and for 24- and 72-hour windows too.
- **The next exam takes over.** In the 0–2 days before an exam, **74%** of my course-related AI messages are about that exam's course, against 15% if the exams are shuffled between courses (p = 0.0025).
- **The calendar alone predicts the course.** Without reading any text, a random forest names the right course for **61%** of exchanges, against 21% for always guessing the most common course. What matters most is how soon each course's next event is.
- **Deadlines don't do it.** SUCourse homework and project deadlines show no run-up: in the 48 hours before one I send fewer messages about that course than usual (about 0.3×).
- **No effect found** for late-night use before exams, a drop after exams, or presentations.

Data: about 5,800 messages in 340 conversations (October–December 2026) and 31 course events from my calendar plus 33 deadlines, quizzes and in-class exercises from SUCourse. Course labels are about 90% accurate on a held-out hand-labelled sample.

## Data

All the data is my own. None of it is in this repository.

| Source | What it gives | How I got it |
|---|---|---|
| ChatGPT | Every message with a timestamp | Settings → Data controls → Export data |
| Claude | Every message with a timestamp | Settings → Privacy → Export data |
| Apple Calendar | Exams, presentations, deadlines, meetings | Exported as `.ics` |
| SUCourse | Homework and project deadlines, quizzes, in-class exercises | Copied by hand from the Calendar month view into `data/sucourse_events.csv` (in this repository) |

Scope: this semester only (messages from 1 October 2026; the export ends on 18 December 2026). That is about 5,800 messages in 340 conversations, and 31 course events in my calendar, plus 33 entries from SUCourse.

Courses: CS 308, CS 449, DSA 210, MATH 306, ACC 201, MGMT 201, MKTG 301, ENS 491.

## Method

1. **Parsing.** Both exports are read into one table. For ChatGPT, the active branch of each conversation tree is followed. Times are converted to Istanbul time.
2. **Labelling by course.** Each exchange (my message plus the AI's reply) gets a course or *Other* in four steps:
   1. Explicit course codes or names.
   2. A weighted English/Turkish subject lexicon per course.
   3. The conversation's overall topic as context.
   4. Neighbouring exchanges to fill gaps.

   The labelling is transparent and fully reproducible; I chose it over a small LLM, which is slow on a laptop and weak in Turkish.
3. **Validation.** Two hand-labelled samples check the labels. The held-out test set (126 exchanges) is about 90% correct.
4. **Calendar.** Events are matched to courses and types. A time or date written in the event title overrides the placeholder slot. SUCourse deadlines are added from `data/sucourse_events.csv`; rows where the time of day had to be filled in are marked `assumed`.
5. **Exploration.** Daily activity per course, activity lined up on each event, share of messages about the next exam's course, and time of day.
6. **Hypothesis tests.** Five hypotheses, each with a permutation test. The test moves the events to random times (or shuffles which course has which exam date) and compares the result with my real calendar. P-values are Holm-corrected for multiple testing.
7. **Machine learning.** Logistic regression and a random forest predict each exchange's course from calendar and clock features only, compared with two baselines.

## Results (export of 18 Dec 2026)

| | Hypothesis | Holm-corrected p | Result |
|---|---|---|---|
| H1 | More messages about a course in the 48 h before its exam | 0.0025 | **Significant**: about 10× the course's usual rate; all 9 exams above normal |
| H2 | In the 0–2 days before an exam, most course messages are about that exam's course | 0.0025 | **Significant**: 74% vs 15% with exams shuffled between courses |
| H3 | More late-night (00–05) messages before exams | 0.55 | Not significant |
| H4 | Fewer messages about a course in the week after its exam | 0.55 | Not significant |
| H5 | More messages before presentations or demos | 0.55 | Not significant (only 3 so far) |

H1 and H2 also hold when every message in a conversation gets the conversation's main course. H1 also holds with 24- and 72-hour windows instead of 48 hours (12.3× and 7.4× the usual rate, both p = 0.0005).

**Extension: SUCourse deadlines (H6).** The same test as H1 on the 12 SUCourse deadlines before the export ended gives 0.3× the usual rate (p = 0.95): no run-up. My AI use follows exams, not homework or project deadlines. This test was added after the other five, so it is reported separately.

**Prediction from the calendar alone.** A random forest that sees only calendar and clock features (days until each course's next exam or event, days since its last exam, hour, weekday) names the right course for 61% of exchanges. Always guessing the most common course gets 21%, and the H2 rule (the course whose exam comes next) gets 40%. Most of the information is in how soon each course's next event is (5-fold cross-validation, with each day kept in a single fold).

### Figures

**Messages per day, by course, with calendar events.** Most tall bars sit just before an exam marker (▼).

![Daily messages by course](outputs/fig1_daily_by_course.png)

**Activity lined up on each event** (1 = a normal day for that course). Exam preparation peaks on the day before the exam; presentations, SUCourse deadlines and meetings show no comparable run-up.

![Event-aligned activity](outputs/fig2_event_aligned.png)

**H1: the 48 hours before an exam.** The red line is my real calendar; the grey bars are the same exams moved to random times.

![H1 permutation test](outputs/fig5_H1_null.png)

**H2: the next exam decides the course.** Share of course messages about the next exam's course, by days until that exam, and the same test against shuffled exam schedules.

![Share of messages about the next exam's course](outputs/fig3_next_exam_share.png)
![H2 permutation test](outputs/fig6_H2_null.png)

**H6: SUCourse deadlines.** The same test as H1 around homework and project deadlines. My real calendar (red line) sits below almost all random calendars: no run-up before deadlines.

![H6 permutation test](outputs/fig8_H6_deadlines_null.png)

**Which calendar information predicts the course.** Accuracy drop when each kind of feature is shuffled.

![Calendar model feature importance](outputs/fig7_calendar_model_importance.png)

**Conclusion.** My AI use for a course is driven by its exam date. It switches on in the last two days and switches to whichever exam comes next.

**Limitations.**
- One person and one semester, with 9 exams.
- SUCourse deadlines were copied by hand; for a few, the time of day had to be filled in.
- The labels are about 90% accurate.
- The analysis is exploratory: the hypotheses were chosen after looking at the data.

## Repository

```
analysis.ipynb      the full analysis, from raw exports to tests
src/                reusable code imported by the notebook
  config.py           courses, semester dates, data location
  parsing.py          reads the Claude and ChatGPT exports, builds exchanges
  labelling.py        course lexicon, labelling steps, accuracy check
  calendar_events.py  reads the .ics calendar, tags course and event type
data/sucourse_events.csv  deadlines, quizzes and in-class exercises copied from SUCourse
gold_dev.csv        hand labels used while building the labeller (exchange IDs only)
gold_test.csv       held-out hand labels for the accuracy check (exchange IDs only)
requirements.txt    Python packages
tests/              unit tests for the calendar parsing (run with pytest)
outputs/            figures and aggregate tables (no message text)
```

## Reproducing

The raw exports live in a separate folder outside this repository:

```
DSA DATA/
├── ChatGPT Data/conversations-*.json
├── Claude Data/conversations.json
└── calendardata.ics
```

The notebook looks for it at `~/Desktop/DSA DATA` by default. To use another location, set the `DSA_DATA_DIR` environment variable. Then run all cells:

```bash
pip install -r requirements.txt
export DSA_DATA_DIR="/path/to/DSA DATA"   # only if the data is somewhere else
jupyter notebook analysis.ipynb
```

The calendar parsing has unit tests (`tests/`); run them with `pytest` from the repository folder.

## Privacy

The raw exports are never committed. The notebook prints only counts, figures and anonymous conversation IDs, never message text.

## AI use disclosure

Claude (Anthropic) helped with code, the labelling lexicon, drafting the hand labels (which I reviewed), and this README. I made the project decisions and the interpretations.
