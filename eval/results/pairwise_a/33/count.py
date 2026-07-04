import re

with open('/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad/pairwise_a/33/match_quote10_ab.txt') as f:
    text = f.read()

def extract(tag):
    start = text.index(f'[WRITER {tag}]') + len(f'[WRITER {tag}]')
    end = text.index(f'[/WRITER {tag}]')
    return text[start:end]

for tag in ['A0493', 'A0488']:
    piece = extract(tag)
    total_words = len(piece.split())
    # find quoted dialogue - text between " ... "
    quotes = re.findall(r'"([^"]*)"', piece)
    quote_words = sum(len(q.split()) for q in quotes)
    print(tag, 'total_words=', total_words, 'quote_words=', quote_words, 'pct=', round(100*quote_words/total_words,1))
