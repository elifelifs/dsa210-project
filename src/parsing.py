"""Read the Claude and ChatGPT exports and turn them into messages and exchanges."""
import glob
import json
from pathlib import Path

import pandas as pd

from .config import TZ


def to_local(x, tz=TZ):
    """Epoch seconds or ISO string -> timezone-aware timestamp in `tz`."""
    if x is None or x == '':
        return pd.NaT
    if isinstance(x, (int, float)):
        return pd.Timestamp(x, unit='s', tz='UTC').tz_convert(tz)
    return pd.Timestamp(x).tz_convert(tz)


def parse_claude(path, tz=TZ):
    """Claude export: one list of conversations, each with its messages in order."""
    rows, convs = [], []
    for c in json.load(open(path, encoding='utf-8')):
        convs.append(dict(source='claude', conv_id=c['uuid'], title=c.get('name') or ''))
        for i, m in enumerate(c['chat_messages']):
            texts, n_att = [], 0
            for it in m.get('content') or []:
                t = it.get('type')
                if t == 'text':
                    texts.append(it.get('text') or '')
                elif t in ('image', 'document'):
                    n_att += 1
            n_att += len(m.get('attachments') or []) + len(m.get('files') or [])
            rows.append(dict(source='claude', conv_id=c['uuid'], idx=i,
                             role='user' if m['sender'] == 'human' else 'assistant',
                             ts=to_local(m['created_at'], tz), text='\n'.join(texts), n_attach=n_att))
    return rows, convs


def parse_chatgpt(paths, tz=TZ):
    """ChatGPT export: each conversation is a tree (edits and regenerations make branches).
    We follow the active branch, from current_node back to the root."""
    rows, convs = [], []
    for p in paths:
        for c in json.load(open(p, encoding='utf-8')):
            mp, path, node = c['mapping'], [], c.get('current_node')
            while node and node in mp:
                path.append(mp[node])
                node = mp[node].get('parent')
            convs.append(dict(source='chatgpt', conv_id=c['conversation_id'], title=c.get('title') or ''))
            i = 0
            for n in reversed(path):
                m = n.get('message')
                if not m or m['author']['role'] not in ('user', 'assistant'):
                    continue
                content, md = m['content'], m.get('metadata') or {}
                if content.get('content_type') in ('thoughts', 'reasoning_recap', 'user_editable_context') \
                        or md.get('is_visually_hidden_from_conversation'):
                    continue
                texts, n_att = [], 0
                for part in content.get('parts') or []:
                    if isinstance(part, str):
                        texts.append(part)
                    elif isinstance(part, dict):
                        if 'image' in str(part.get('content_type', '')):
                            n_att += 1
                        elif part.get('text'):
                            texts.append(part['text'])
                n_att = max(n_att, len(md.get('attachments') or []))
                text = '\n'.join(texts)
                if not text.strip() and n_att == 0:
                    continue
                rows.append(dict(source='chatgpt', conv_id=c['conversation_id'], idx=i, role=m['author']['role'],
                                 ts=to_local(m.get('create_time'), tz), text=text, n_attach=n_att))
                i += 1
    return rows, convs


def load_messages(data_dir, tz=TZ):
    """All messages from both exports, and a table of conversation titles (indexed by conv_id)."""
    data_dir = Path(data_dir)
    r1, c1 = parse_claude(data_dir / 'Claude Data' / 'conversations.json', tz)
    r2, c2 = parse_chatgpt(sorted(glob.glob(str(data_dir / 'ChatGPT Data' / 'conversations-*.json'))), tz)
    messages = pd.DataFrame(r1 + r2)
    conversations = pd.DataFrame(c1 + c2).set_index('conv_id')
    return messages, conversations


def build_exchanges(messages, conversations):
    """One exchange = one message you sent plus the AI's reply to it."""
    ex_rows, cur = [], None
    for (cid, src), g in messages.groupby(['conv_id', 'source'], sort=False):
        turn = 0
        for r in g.itertuples():
            if r.role == 'user':
                if cur:
                    ex_rows.append(cur)
                cur = dict(ex_id=f'{cid}#{turn}', conv_id=cid, source=src, turn=turn, ts=r.ts,
                           user_text=r.text, ai_text='', n_attach=r.n_attach)
                turn += 1
            elif cur is not None and cur['conv_id'] == cid:
                cur['ai_text'] += ('\n' if cur['ai_text'] else '') + r.text
        if cur:
            ex_rows.append(cur)
            cur = None
    exchanges = pd.DataFrame(ex_rows)
    exchanges['title'] = conversations.title.reindex(exchanges.conv_id).fillna('').values
    exchanges['user_words'] = exchanges.user_text.str.split().str.len()
    return exchanges
