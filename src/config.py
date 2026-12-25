"""Project settings: where the data is, the semester and the courses."""
import os
from pathlib import Path

import pandas as pd

TZ = 'Europe/Istanbul'
SEMESTER_START = pd.Timestamp('2026-10-01', tz=TZ)
SEMESTER_END = pd.Timestamp('2027-01-17', tz=TZ)   # end of the final-exam period

COURSES = {
    'CS308':   'Software Engineering',
    'CS449':   'Human-Computer Interaction',
    'DSA210':  'Introduction to Data Science',
    'MATH306': 'Statistical Modelling',
    'ACC201':  'Introduction to Financial Accounting',
    'MGMT201': 'Introduction to Management',
    'MKTG301': 'Introduction to Marketing',
    'ENS491':  'Graduation Project (LLM refusal)',
}
OTHER = 'Other'
LABELS = list(COURSES) + [OTHER]


def data_dir():
    """Folder that holds "ChatGPT Data", "Claude Data" and calendardata.ics.

    It is kept outside the repository so the raw data is never committed. Default: ~/Desktop/DSA DATA;
    set the DSA_DATA_DIR environment variable to use another location.
    """
    path = Path(os.environ.get('DSA_DATA_DIR', Path.home() / 'Desktop' / 'DSA DATA')).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Data folder not found: {path}. Set DSA_DATA_DIR to the folder with the exports.')
    return path
