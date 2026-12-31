"""Read the calendar (.ics) and tag each event with its course and type."""
import re
from datetime import datetime

import icalendar
import pandas as pd

from .config import TZ

EVENT_COURSE = {   # matched against the event title, lower case
    'CS308':   r'cs ?308',
    'CS449':   r'cs ?449|\b449\b',
    'DSA210':  r'dsa ?210|\bdsa\b',
    'MATH306': r'math ?306',
    'ACC201':  r'\bacc ?201|accounting',
    'MGMT201': r'mgmt',
    'MKTG301': r'mktg',
    'ENS491':  r'ens ?491|\b491\b',
}
EVENT_TYPE = [     # first match wins
    ('exam',         r'midterm|final(?! (?:demo|pres|prs|report))|quiz|vize'),
    ('presentation', r'\bpres|\bprs|sunum|demo'),
    ('deadline',     r'submission|sumbission|teslim|proje\b'),
    ('meeting',      r'toplant|meeting|grup'),
]
# Calendar entries whose date was wrong in the calendar itself: title -> real date.
DATE_FIXES = {'FINAL PRSENTATION CS449': '2026-12-22'}   # the CS449 final presentation took place on 22 Dec

TR_MONTHS = {'ocak': 1, 'şubat': 2, 'mart': 3, 'nisan': 4, 'mayıs': 5, 'haziran': 6, 'temmuz': 7,
             'ağustos': 8, 'eylül': 9, 'ekim': 10, 'kasım': 11, 'aralık': 12}


def corrected_start(start, title):
    """Event titles often carry the real date or time ('10 OCAK DSA PROJE', 'CS449 MIDTERM 11.00')
    while the calendar entry sits at a placeholder slot. Prefer what the title says."""
    t = title.lower()
    m = re.search(r'\b(\d{1,2}) (' + '|'.join(TR_MONTHS) + r')\b', t)
    if m:
        start = start.replace(month=TR_MONTHS[m.group(2)], day=int(m.group(1)))
    m = (re.search(r'\b(\d{1,2})(?:[.:](\d{2}))?\s*-\s*\d{1,2}', t)      # a range: '9-11.30', '3-4'
         or re.search(r'\b(\d{1,2})[.:](\d{2})\b', t))                   # a single time: '11.00'
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if h < 8:
            h += 12                            # '5.30' means 17:30
        start = start.replace(hour=h, minute=mi)
    return start


def tag_course(title):
    t = title.lower()
    return next((c for c, p in EVENT_COURSE.items() if re.search(p, t)), None)


def tag_type(title):
    t = title.lower()
    return next((k for k, p in EVENT_TYPE if re.search(p, t)), None)


def load_events(ics_path, start, end, observed_until, tz=TZ):
    """All timed events between start and end, tagged with course, type and corrected start time.

    `observed` says whether the event happened before `observed_until` (the last chat message).
    """
    cal = icalendar.Calendar.from_ical(open(ics_path, 'rb').read())
    rows = []
    for e in cal.walk('VEVENT'):
        s = e.get('DTSTART').dt
        if not isinstance(s, datetime):        # all-day entries
            continue
        rows.append(dict(title=str(e.get('SUMMARY', '')).strip(), cal_start=pd.Timestamp(s).tz_convert(tz)))
    events = pd.DataFrame(rows)
    events = events[(events.cal_start >= start) & (events.cal_start <= end)].copy()
    events['course'] = events.title.map(tag_course)
    events['type'] = events.title.map(tag_type)
    events['start'] = [corrected_start(s, t) for s, t in zip(events.cal_start, events.title)]
    for title, day in DATE_FIXES.items():
        hit = events.title == title
        events.loc[hit, 'start'] = [pd.Timestamp(f'{day} {s:%H:%M}', tz=tz) for s in events.loc[hit, 'start']]
    events['date'] = events.start.dt.normalize()
    events['observed'] = events.start <= observed_until
    events['source'] = 'calendar'
    return events.reset_index(drop=True)


def load_sucourse(csv_path, start, end, observed_until, tz=TZ):
    """Course deadlines, quizzes and in-class exercises copied by hand from the SUCourse calendar
    (month view), which the personal calendar does not contain. Midterms are left out of the file
    because they are already in the calendar. `assumed` marks rows where the time of day was not
    visible in SUCourse and was filled in by hand."""
    ev = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    ev['start'] = pd.to_datetime(ev.start).dt.tz_localize(tz)
    ev = ev[(ev.start >= start) & (ev.start <= end)].copy()
    ev['date'] = ev.start.dt.normalize()
    ev['observed'] = ev.start <= observed_until
    ev['source'] = 'sucourse'
    return ev.reset_index(drop=True)
