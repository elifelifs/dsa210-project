"""Label each exchange with the course it is about (or Other), and check the labels against hand labels.

Steps:
1. explicit mentions of a course code or name (explicit_counts / explicit_label)
2. a weighted English/Turkish subject lexicon per course, plus the chat's average score (lexicon_label)
3. filling gaps from neighbouring exchanges in the same chat (smooth_labels)
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import COURSES, OTHER

# ---- Step 1: explicit mentions ------------------------------------------------------------------
# In your message or the AI's reply (the AI often names the course when it reads your slides:
# "These are your MKTG 301 Session 9 slides").
EXPLICIT = {
    'CS308':   r'\bcs\s?-?308\b|software engineering|yaz[ıi]l[ıi]m m[üu]hendisli',
    'CS449':   r'\bcs\s?-?[45]49\b|human[- ]computer interaction|insan[- ]bilgisayar etkile',
    'DSA210':  r'\bdsa\s?-?210\b|introduction to data science|veri bilimine giri',
    'MATH306': r'\bmath\s?-?306\b|statistical modell?ing|istatistiksel modelleme',
    'ACC201':  r'\bacc\s?-?201\b|financial accounting|finansal muhasebe',
    'MGMT201': r'\bmgmt\s?-?201\b|introduction to management|y[öo]netime giri',
    'MKTG301': r'\bmktg\s?-?301\b|introduction to marketing|principles of marketing|pazarlamaya giri',
    'ENS491':  r'\bens\s?-?49[12]\b|graduation project|bitirme projes',
}

# ---- Step 2: course lexicon ---------------------------------------------------------------------
# Terms come from each course's subject matter (English and Turkish, since you ask in Turkish and your
# slides are in English), checked against the words most typical of the conversations that name a course.
# Weight 3 = only this course uses it; 1 = typical of the course.
LEXICON = {
 'ACC201': {3: r'debit|journal entr|yevmiye|retained earnings|dağıtılmamış kâr|receivable|payable|özkaynak|temettü|dividend|accrual|tahakkuk|deferr|prepaid|peşin ödenmiş|depreciation|amortisman|balance sheet|bilanço|income statement|gelir tablosu|trial balance|mizan|adjusting entr|düzeltme kayd|\bias \d|ifrs|share capital|ledger|t-account|lump[- ]sum|cost of goods|\bcogs\b|accounting|muhasebe|warranty provision|bad debt|şüpheli alacak',
            1: r'liabilit|\bassets?\b|varlıklar|borçlar|revenue|hasılat|expenses?\b|giderler|nakit|\bcash\b|inventory|envanter|equity|unearned|interest receivable'},
 'MGMT201': {3: r'\bmgmt\b|mintzberg|managerial role|maximin|maximax|minimax|expected monetary|break[- ]even|başa ?baş|net present value|\bnpv\b|data table|goal seek|newsvendor|business plan|iş planı|vending|yo[gğ]urt|granola|progress diary|fresh bowl|forecast|moving average|hareketli ortalama|\bmad\b|exponential smoothing|üstel düzeltme|demand process|talep süreci|swot|span of control|departmentali|feedforward|bounded rationality|sınırlı rasyonellik|herzberg|maslow|qualtrics',
             1: r'management|yönetim|manager|yönetici|planning|organizing|organizasyon yapı|organizational|örgüt|decision[- ]making|karar verme|leadership|liderlik|motivation|motivasyon|stakeholder|paydaş|corporate social|pivot|excel|controlling|kontrol süreci|feedback control|tahmin|recitation|peer evaluation|regression|regresyon'},
 'MKTG301': {3: r'marketing|pazarlama|segmentation|segmentasyon|positioning|konumlandırma|marketing mix|\b4p\b|advertis|reklam|tutundurma|distribution channel|dağıtım kanal|retailer|perakende|product life cycle|ürün yaşam|customer loyalty|müşteri sadakat|brand equity|marka değeri|longchamp|le pliage|\bzara\b|\bimc\b|integrated marketing',
             1: r'\bbrand|marka|consumer|tüketici|customer value|müşteri değer|pricing|fiyatlandırma|purchase decision|satın alma|market research|pazar araştırma|luxury|lüks|premium|promotion|channel|kanal'},
 'CS308': {3: r'\buml\b|use[- ]case|class diagram|sınıf diyagram|sequence diagram|sıralama diyagram|state diagram|activity diagram|scrum|sprint|backlog|user stor|kanban|waterfall|şelale model|çevik|agile|software requirement|yazılım gereksinim|design pattern|tasarım kalıb|observer pattern|singleton|factory method|refactor|unit test|pytest|junit|design by contract|precondition|postcondition|class invariant|coupling|cohesion|liskov|\bsolid\b|pull request|\brebase|immutable',
            1: r'\bjava\b|\bclass\b|sınıf|interface|arayüz sınıf|polymorph|encapsulation|kapsülleme|requirement|gereksinim|\bgit\b|branch|commit|merge|\bapi\b|frontend|backend|ticket|test case|assert|\bvoid\b|\bpublic\b|\bprivate\b'},
 'CS449': {3: r'\bhci\b|human[- ]computer|usability|kullanılabilirlik|fitts|hick|\bgoms\b|\bklm\b|keystroke[- ]level|heuristic evaluation|nielsen|affordance|signifier|gulf of|mental model|zihinsel model|cognitive walkthrough|think[- ]aloud|user[- ]centered|kullanıcı merkezli|wireframe|persona\b|interaction design|etkileşim tasarım|\bwpm\b|\bhmi\b|siemens|arduino|smart ?light|akıllı ışık|\bsus\b|nasa[- ]tlx|within[- ]subjects|between[- ]subjects',
            1: r'user study|kullanıcı çalışma|participant|katılımcı|prototyp|prototip|\bux\b|user experience|kullanıcı deneyim|kullanıcı|\busers?\b|task analysis|görev analiz|swipe|touch|dokunmatik|accessib|erişilebilir|sensor|sensör'},
 'DSA210': {3: r'data science|veri bilim|pandas|numpy|matplotlib|seaborn|altair|jupyter|\beda\b|exploratory data|keşifsel|outlier|aykırı değer|\biqr\b|boxplot|kutu grafi|scatter ?plot|overplotting|spearman|anscombe|tukey|azimi|varol|taştan|seçim2023|secim2023|kişisel veri|personal data|term project|machine learning|makine öğrenme|missing data|eksik veri|spurious|sample space|örneklem uzayı|permutation|simülasyon|simulation|bayes',
             1: r'histogram|correlation|korelasyon|pearson|median|medyan|skew|çarpık|visuali[sz]|görselleştir|dataset|veri seti|\bplot|grafik|\bzar\b|dice|yazı tura|coin|bağımsız|independen|conditional probabilit|koşullu olasılık|probabilit|olasılık|p[- ]value|p[- ]değer|hypothesis|hipotez|type (i|ii|1|2) error|tip (i|ii|1|2) hata|discrete data|kesikli veri|categorical|kategorik'},
 'MATH306': {3: r'estimator|tahmin edici|kestirici|unbiased|yansız|maximum likelihood|en çok olabilirlik|\bmle\b|method of moments|momentler yöntem|sufficient statistic|yeterli istatistik|fisher information|cram[eé]r|neyman|most powerful|en güçlü|critical region|kritik bölge|likelihood ratio|olabilirlik oranı|moment generating|relative efficiency|göreli etkinlik|\\theta|θ|\\hat',
              1: r'confidence interval|güven aralığı|hypothesis test|hipotez test|chi[- ]?square|ki[- ]?kare|t[- ]test|least squares|en küçük kareler|central limit|merkezi limit|\bclt\b|sampling distribution|örneklem dağılım|variance|varyans|distribution|dağılım|probability density|\bcdf\b|exponential distribution|üstel dağılım|poisson|binom|integral|\\frac|\\sigma|σ|expected value|beklenen değer'},
 'ENS491': {3: r'refusal|jailbreak|harmful|harmless|zararlı (istek|prompt)|activation steering|steering vector|ablation|arditi|contrastive pair|residual stream|red[- ]team|advbench|harmbench|strongreject|\bllama\b|\bqwen\b|\bgemma\b|\bapis\b|bitirme projes|graduation project|\bens\b|progress report',
             1: r'\bllms?\b|large language model|büyük dil model|alignment|hizalama|activation|aktivasyon|layer|katman|transformer|safety|\bgpu\b|cluster|hugging ?face'},
}
COMPILED = {c: [(w, re.compile(p)) for w, p in d.items()] for c, d in LEXICON.items()}

EXPLICIT_WEIGHT = 5    # naming the course outweighs any single subject term
CONTEXT_WEIGHT = 1.0   # weight of the chat's average score
MIN_SCORE = 4          # an exchange gets a label only if its best score is at least this ...
MIN_RATIO = 1.5        # ... and at least this many times the second-best score

# ---- Step 3: gaps -------------------------------------------------------------------------------
MAX_GAP = 3            # look at most 3 exchanges back or forward
DOMINANT = 0.7         # otherwise fall back to the chat's main course if it has one


def _texts(exchanges):
    return exchanges.title + ' \n ' + exchanges.user_text + ' \n ' + exchanges.ai_text


def explicit_counts(exchanges):
    """How often each course code or name appears in each exchange (incl. the chat title)."""
    texts = (exchanges.user_text + ' ' + exchanges.ai_text + ' ' + exchanges.title).str.lower()
    return pd.DataFrame([{c: len(re.findall(p, t)) for c, p in EXPLICIT.items()} for t in texts],
                        index=exchanges.index)


def explicit_label(H):
    """The course an exchange names, or NaN. Ambiguous when another course is named nearly as often."""
    has = H.sum(1) > 0
    second = pd.Series(np.sort(H.values, 1)[:, -2], index=H.index)
    ambiguous = has & (H.gt(0).sum(1) > 1) & (H.max(1) < 2 * second)
    return H.idxmax(1).where(has & ~ambiguous), has, ambiguous


def lexicon_scores(exchanges, H):
    """Weighted lexicon score per course and exchange, with explicit mentions added on top."""
    rows = []
    for t in _texts(exchanges).str.lower():
        rows.append({c: sum(w * len(rx.findall(t)) for w, rx in pats) for c, pats in COMPILED.items()})
    S = pd.DataFrame(rows, index=exchanges.index)
    return (S + EXPLICIT_WEIGHT * H[S.columns])[list(COURSES)]


def confident_label(B, min_score=MIN_SCORE, min_ratio=MIN_RATIO):
    """Best course if it is clearly ahead, else NaN; also returns the margin over the second best."""
    best = B.max(1)
    second = pd.Series(np.sort(B.values, 1)[:, -2], index=B.index)
    ok = (best >= min_score) & (best >= min_ratio * second)
    return B.idxmax(1).where(ok), best - second


def lexicon_label(exchanges, S, context_weight=CONTEXT_WEIGHT, min_score=MIN_SCORE, min_ratio=MIN_RATIO):
    """Add the chat's average score, so a passing mention does not outweigh what the whole chat is about."""
    B = S + context_weight * S.groupby(exchanges.conv_id).transform('mean')
    return confident_label(B, min_score, min_ratio)


def smooth(labels, max_gap=MAX_GAP, dominant_share=DOMINANT, other=OTHER):
    """Fill unlabelled exchanges of one chat from the nearest labelled one, or the chat's main course."""
    labels = list(labels)
    n, out = len(labels), labels[:]
    known = [i for i, l in enumerate(labels) if isinstance(l, str)]
    counts = pd.Series([labels[i] for i in known]).value_counts()
    dominant = counts.index[0] if len(counts) and counts.iloc[0] / counts.sum() >= dominant_share else None
    for i in range(n):
        if isinstance(labels[i], str):
            continue
        prev = next((j for j in range(i - 1, max(-1, i - max_gap - 1), -1) if isinstance(labels[j], str)), None)
        nxt = next((j for j in range(i + 1, min(n, i + max_gap + 1)) if isinstance(labels[j], str)), None)
        if prev is not None and (nxt is None or i - prev <= nxt - i):
            out[i] = labels[prev]
        elif nxt is not None:
            out[i] = labels[nxt]
        else:
            out[i] = dominant if dominant else other
    return out


def smooth_labels(exchanges, col='lex_label'):
    """Apply `smooth` chat by chat. Returns exchanges sorted by chat and turn, with rule_label and label_source."""
    ex = exchanges.sort_values(['conv_id', 'turn']).reset_index(drop=True)
    ex['rule_label'] = np.concatenate([smooth(g[col].values) for _, g in ex.groupby('conv_id', sort=False)])
    ex['label_source'] = np.where(ex[col].notna(), 'lexicon', np.where(ex.rule_label == OTHER, 'none', 'context'))
    return ex


def evaluate(gold_file, exchanges, pred_col='rule_label', verbose=True):
    """Compare predictions with a hand-labelled file (columns ex_id, gold, unsure)."""
    gold = pd.read_csv(gold_file)
    df = gold.merge(exchanges[['ex_id', pred_col]], on='ex_id', how='left')
    missing = df[pred_col].isna().sum()
    if missing:
        print(f'  {missing} labelled exchanges were not found (export changed?) and are skipped')
        df = df.dropna(subset=[pred_col])
    acc = (df.gold == df[pred_col]).mean()
    prec = (df.gold == df[pred_col]).groupby(df[pred_col]).mean()
    share = exchanges[pred_col].value_counts(normalize=True).reindex(prec.index)
    est = (prec * share).sum() / share.sum()
    sure = df[df.unsure == 0]
    if verbose:
        print(f'{gold_file}: n={len(df)}, accuracy {acc:.1%}, macro F1 {f1_score(df.gold, df[pred_col], average="macro"):.2f}, '
              f'without unsure rows {(sure.gold == sure[pred_col]).mean():.1%}, estimated overall accuracy {est:.1%}')
    return df
