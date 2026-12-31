"""Tests for the calendar parsing in src/calendar_events.py. Run with:  pytest"""
import pandas as pd
import pytest

from src.calendar_events import corrected_start, tag_course, tag_type

TZ = 'Europe/Istanbul'


def at(s):
    return pd.Timestamp(s, tz=TZ)


# ---- the real time or date written in the title wins over the calendar slot --------------------
@pytest.mark.parametrize('title, slot, expected', [
    ('CS449 MIDTERM 11.00',          '2026-11-21 14:00', '2026-11-21 11:00'),   # single time
    ('MKTG 301 QUIZ 12.40',          '2026-11-09 16:00', '2026-11-09 12:40'),
    ('DSA210 FINAL 9-11.30',         '2027-01-06 08:00', '2027-01-06 09:00'),   # range: start time
    ('CS308 FINAL 9.00-11.30',       '2027-01-09 08:00', '2027-01-09 09:00'),
    ('MATH306 FINAL 17.30-20.00',    '2027-01-06 08:00', '2027-01-06 17:30'),
    ('491 TOPLANTI 3-4 zoom',        '2026-10-13 17:00', '2026-10-13 15:00'),   # '3' means 15:00
    ('MGMT201 5.30 TOPLANTI',        '2026-12-01 13:00', '2026-12-01 17:30'),   # '5.30' means 17:30
    ('10 OCAK DSA PROJE',            '2027-01-03 20:00', '2027-01-10 20:00'),   # Turkish date
    ('CS308 MIDTERM',                '2026-11-20 14:00', '2026-11-20 14:00'),   # nothing to correct
])
def test_corrected_start(title, slot, expected):
    assert corrected_start(at(slot), title) == at(expected)


# ---- course matching ------------------------------------------------------------------------------
@pytest.mark.parametrize('title, course', [
    ('CS308 MIDTERM', 'CS308'),
    ('PROGRESS DEMO CS308', 'CS308'),
    ('449 PRESENATAION', 'CS449'),
    ('DSA210 MIDTERM', 'DSA210'),
    ('10 OCAK DSA PROJE', 'DSA210'),
    ('MATH306 MIDTERM', 'MATH306'),
    ('ACCOUNTING MIDTERM', 'ACC201'),
    ('ACC201 FINAL 14.40-17.10', 'ACC201'),
    ('MGMT PRESENTATON', 'MGMT201'),
    ('MKTG MIDTERM', 'MKTG301'),
    ('491 TOPLANTI 15.00', 'ENS491'),
    ('ENS491 GRUP TOPLANTISI', 'ENS491'),
    ('THE BLAZE KONSER', None),          # personal events are not courses
    ('STAJ SUNUM', None),
])
def test_tag_course(title, course):
    assert tag_course(title) == course


# ---- event type -----------------------------------------------------------------------------------
@pytest.mark.parametrize('title, kind', [
    ('MGMT201 MIDTERM2', 'exam'),
    ('MKTG 301 QUIZ 12.40', 'exam'),
    ('DSA210 FINAL 9-11.30', 'exam'),
    ('CS308 FINAL DEMO', 'presentation'),            # a final demo is not an exam
    ('FINAL PRSENTATION CS449', 'presentation'),     # typo in the calendar
    ('449 PRESENATAION', 'presentation'),
    ('491 SUNUM', 'presentation'),
    ('FINAL REPORT SUMBISSION CS449', 'deadline'),
    ('10 OCAK DSA PROJE', 'deadline'),
    ('491 TOPLANTI 15.00', 'meeting'),
])
def test_tag_type(title, kind):
    assert tag_type(title) == kind


# ---- the SUCourse deadlines file ------------------------------------------------------------------
from src.calendar_events import load_sucourse
from src.config import COURSES

SUCOURSE = load_sucourse('data/sucourse_events.csv', at('2026-10-01'), at('2027-01-17'),
                         observed_until=at('2026-12-18 23:00'))


def test_sucourse_courses_and_types_are_known():
    assert set(SUCOURSE.course) <= set(COURSES)
    assert set(SUCOURSE.type) <= {'deadline', 'quiz', 'in-class'}


def test_sucourse_has_no_midterms():          # midterms come from the personal calendar only
    assert not SUCOURSE.title.str.contains('midterm', case=False).any()


def test_sucourse_observed_flag():
    cut = at('2026-12-18 23:00')
    assert SUCOURSE.loc[SUCOURSE.start <= cut, 'observed'].all()
    assert not SUCOURSE.loc[SUCOURSE.start > cut, 'observed'].any()
