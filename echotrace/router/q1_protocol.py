"""Input and output protocol shared by Q1 inference and offline evaluation."""

import json
import re


def inference_view(row, settings):
    messages=[{'role':m['role'],'text':m['text']} for m in row['messages']]
    if not messages or messages[-1]['role']!='them':
        raise ValueError('latest message must be from them')
    if any(m['role'] not in ('me','them') for m in messages):
        raise ValueError('unknown speaker')
    return {'history':messages[:-1], 'current':messages[-1], 'draft':row.get('draft',''), 'settings':dict(settings)}


def render_view(view):
    names={'me':'我','them':'对方'}
    history='\n'.join(names[m['role']]+'：'+m['text'] for m in view['history']) or '（无）'
    return ('【用户实际设置】\n'+json.dumps(view['settings'],ensure_ascii=False,sort_keys=True)
            +'\n【已发送历史，按顺序】\n'+history+'\n【当前待回应消息】\n对方：'+view['current']['text']
            +'\n【本人未发送草稿，不是历史】\n'+(view['draft'] or '（无）'))


def parse_internal(text, truncated=False):
    if truncated:return {'internal':None,'external':None,'error':'truncated'}
    if not re.fullmatch(r'[0-7]',text.strip()):return {'internal':None,'external':None,'error':'invalid_number'}
    code=int(text.strip())
    return {'internal':code,'external':code if code in (1,2,3,4) else 0,'error':None}
