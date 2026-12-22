"""Check every number in the paper's manuscript against the source it claims to come from.

As in [P3] (scripts/check_manuscript.py there), each number in the text carries, in an HTML comment right
after it, the key of the value it reports; the comment is invisible in the rendered document. The check
recomputes the value and compares it at the number's printed precision, so a number taken from the wrong
seed, estimand, clustering or benchmark fails even if it appears somewhere in an output file.

Tag syntax, immediately after the number (no space):

  measured c, results/wn18rr_analysis/records.tsv
    0.6337<!--v:E2/primary/complex/mean/W-->
    −0.0057<!--v:E2/primary/conve-distmult/mean/delta_O-->
    [−0.0103<!--v:E2/primary/conve-distmult/mean/delta_O.lo-->, ...]
    +0.0104<!--v:E2/primary/conve-distmult/mean/delta_target/head-->      (6th part: cluster, default triple)
    4,094<!--v:E2/posthoc_noleak/complex/mean/auc_O.n-->                  (.n reads n_queries)
    0.483<!--min:E2/primary/transe,conve,distmult,rescal,complex/mean/intrusion-->
    15<!--count(excl0):E2/primary/*-*/mean/delta_target-->              (*-* matches every pair subject)
    aggregator  v (exactly one record), mean, min, max, n (records matched), count(COND)
                COND: lo>0, hi<0, excl0, incl0, v>0, v<0
    key         design/estimand/subject/seed/quantity[.lo|.hi|.n][/cluster]; any part may be a comma
                list, and each item may use the wildcard * (shell-style, e.g. transe-* or *-*)
  tool cards and other JSON
    63.4<!--card:wn18rr@exclusion.W|pct-->%
    0.967<!--card:yago3-10@rule_diagnosis.best.jaccard-->
    0.926<!--card:wn18rr@depth_profile.by_depth[0].excluded_share-->
    1,011<!--json:../tool/library/cards/wn18rr.json@hygiene.reverse_leakage.by_relation._derivationally_related_form.leaking-->
  pilot table, pilot_decidability.tsv (row = start of the benchmark name; #k = k-th number in the cell,
  counting every number in it, e.g. the 10 of '10-core')
    0.3318<!--pilot:Amazon-Book@verification#2-->
  a text result file (the regex's first group is the number; commas are ignored)
    112,199<!--txt:results/wn18rr_target/summary.txt@universe V \\(synsets with >= 1 target triple\\): (\\d+)-->
  arithmetic on other tags (each {…} is a tag without its comment markers)
    35<!--calc:100*{v:...a...}/{v:...b...}-->%
  not machine-checkable (another paper, a log, a design decision): listed for a manual check
    9<!--src:RUN_LOG.md 2026-10-20, A100 hours per NBFNet seed-->

  transforms   |neg |abs |pct (x100) |comp (1 - x), applied to each value (before aggregating)

A number printed with k decimals passes if the source value lies within half a unit of its last printed
digit. Signs are compared as printed (U+2212 counts as a minus); thousands separators are ignored.

Numbers without a tag are listed as warnings (decimals, percentages and integers of 1,000 or more), outside
the reference list, code, links and citation brackets. Each needs a tag or a reason.

usage: python -E -P check_manuscript.py [MANUSCRIPT=MANUSCRIPT.md]   (paths relative to experiments/)
       python -E -P check_manuscript.py --selftest
"""
import csv
import fnmatch
import json
import os
import re
import sys

P4 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RECORDS = os.path.join(P4, 'results', 'wn18rr_analysis', 'records.tsv')
CARDS = os.path.normpath(os.path.join(P4, '..', 'tool', 'library', 'cards'))
PILOT = os.path.join(P4, 'pilot_decidability.tsv')
NUM = r'[+\-−]?\d[\d,]*(?:\.\d+)?'
TAGGED = re.compile(rf'({NUM})(%?)<!--\s*((?:(?!-->)[^\r\n])*?)\s*-->')
UNTAGGED = re.compile(rf'(?<![\w.\-/])({NUM})(%?)(?!\w|\.\d|<!--|%<!--)')   # a sentence-final period still counts
TRANSFORMS = {'neg': lambda v: -v, 'abs': abs, 'pct': lambda v: 100 * v, 'comp': lambda v: 1 - v}


class Sources:
    def __init__(self):
        self._records = None
        self._json = {}
        self._pilot = None

    @property
    def records(self):
        if self._records is None:
            with open(RECORDS, newline='', encoding='utf-8') as fh:
                self._records = list(csv.DictReader(fh, delimiter='\t'))
        return self._records

    def json(self, path):
        if path not in self._json:
            with open(path, encoding='utf-8') as fh:
                self._json[path] = json.load(fh)
        return self._json[path]

    @property
    def pilot(self):
        if self._pilot is None:
            with open(PILOT, newline='', encoding='utf-8') as fh:
                self._pilot = list(csv.DictReader(fh, delimiter='\t'))
        return self._pilot


def transform(x, trans):
    for t in filter(None, trans.split('|')):
        if t not in TRANSFORMS:
            raise ValueError(f'unknown transform |{t}')
        x = TRANSFORMS[t](x)
    return x


def split_trans(spec):
    m = re.fullmatch(r'(.*?)((?:\|(?:neg|abs|pct|comp))*)', spec)
    return m.group(1), m.group(2)


def match(part, value):
    return any(fnmatch.fnmatchcase(value, alt) for alt in part.split(','))


def from_records(spec, src):
    m = re.fullmatch(r'(v|mean|min|max|n|count\(([^)]*)\)):(.+)', spec)
    if not m:
        raise ValueError(f"cannot parse tag '{spec}'")
    agg, cond, rest = m.group(1), m.group(2), m.group(3)
    key, trans = split_trans(rest)
    parts = key.split('/')
    if len(parts) == 5:
        parts.append('triple')
    if len(parts) != 6:
        raise ValueError(f"record key needs 5 or 6 parts: '{key}'")
    field = 'value'
    for suf, col in (('.lo', 'lo'), ('.hi', 'hi'), ('.n', 'n_queries')):
        if parts[4].endswith(suf):
            parts[4], field = parts[4][:-len(suf)], col
    names = ('design', 'estimand', 'subject', 'seed', 'quantity', 'cluster')
    hits = [r for r in src.records if all(match(p, r[n]) for p, n in zip(parts, names))]
    if not hits:
        raise ValueError(f"no record matches '{key}'")
    if agg == 'n':
        return float(len(hits))
    if agg.startswith('count'):
        tests = {'lo>0': lambda r: float(r['lo']) > 0, 'hi<0': lambda r: float(r['hi']) < 0,
                 'excl0': lambda r: float(r['lo']) > 0 or float(r['hi']) < 0,
                 'incl0': lambda r: float(r['lo']) <= 0 <= float(r['hi']),
                 'v>0': lambda r: float(r['value']) > 0, 'v<0': lambda r: float(r['value']) < 0}
        if cond not in tests:
            raise ValueError(f"unknown count condition '{cond}'")
        return float(sum(tests[cond](r) for r in hits))
    vals = [transform(float(r[field]), trans) for r in hits]
    if agg == 'v':
        if len(vals) != 1:
            raise ValueError(f"'v:' matched {len(vals)} records for '{key}'; use mean/min/max")
        return vals[0]
    return {'mean': sum(vals) / len(vals), 'min': min(vals), 'max': max(vals)}[agg]


def walk(obj, path, where):
    for step in re.findall(r'[^.\[\]]+|\[\d+\]', path):
        try:
            obj = obj[int(step[1:-1])] if step.startswith('[') else obj[step]
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"{where}: no '{step}' on the path '{path}'") from None
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise ValueError(f"{where}@{path} is not a number ({type(obj).__name__})")
    return float(obj)


def from_json(spec, src):
    m = re.fullmatch(r'(card|json):([^@]+)@(.+)', spec)
    if not m:
        raise ValueError(f"cannot parse tag '{spec}'")
    kind, where, rest = m.groups()
    path, trans = split_trans(rest)
    file = os.path.join(CARDS, where + '.json') if kind == 'card' else os.path.normpath(os.path.join(P4, where))
    if not os.path.exists(file):
        raise ValueError(f'no file {os.path.relpath(file, P4)}')
    return transform(walk(src.json(file), path, where), trans)


def numbers_in(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)]


def from_pilot(spec, src):
    m = re.fullmatch(r'pilot:([^@]+)@([^#]+)#(\d+)', split_trans(spec)[0])
    if not m:
        raise ValueError(f"cannot parse tag '{spec}' (pilot:ROW@COLUMN#k)")
    row, col, k = m.group(1), m.group(2), int(m.group(3))
    rows = [r for r in src.pilot if r['benchmark'].startswith(row)]
    if len(rows) != 1:
        raise ValueError(f"pilot row '{row}' matches {len(rows)} rows")
    if col not in rows[0]:
        raise ValueError(f"pilot table has no column '{col}'")
    nums = numbers_in(rows[0][col])
    if not 1 <= k <= len(nums):
        raise ValueError(f"pilot {row}/{col} has {len(nums)} numbers, not #{k}")
    return transform(nums[k - 1], split_trans(spec)[1])


def from_text(spec, src):
    m = re.fullmatch(r'txt:([^@]+)@(.+)', spec)
    if not m:
        raise ValueError(f"cannot parse tag '{spec}' (txt:PATH@REGEX)")
    file, rest = os.path.normpath(os.path.join(P4, m.group(1))), m.group(2)
    regex, trans = split_trans(rest)
    with open(file, encoding='utf-8') as fh:
        hit = re.search(regex, fh.read())
    if not hit:
        raise ValueError(f'the regex does not match {m.group(1)}')
    return transform(float(hit.group(1).replace(',', '')), trans)


def evaluate(spec, src):
    if spec.startswith('calc:'):
        expr = re.sub(r'\{([^{}]+)\}', lambda m: repr(evaluate(m.group(1), src)), spec[5:])
        if not re.fullmatch(r'[\d.eE+\-*/() ]+', expr):
            raise ValueError(f"calc: only numbers and + - * / ( ) are allowed: '{expr}'")
        return float(eval(expr, {'__builtins__': {}}, {}))       # noqa: S307 -- checked to be pure arithmetic
    if spec.startswith(('card:', 'json:')):
        return from_json(spec, src)
    if spec.startswith('pilot:'):
        return from_pilot(spec, src)
    if spec.startswith('txt:'):
        return from_text(spec, src)
    return from_records(spec, src)


def printed(text):
    t = text.replace('−', '-').replace(',', '')
    k = len(t.split('.')[1]) if '.' in t else 0
    return float(t), k


def strip_noncheck(md):
    """Blank out the reference list, code, links and citation groups for the untagged scan."""
    cut = re.search(r'^#+ References\s*$', md, flags=re.M)
    body = md[:cut.start()] if cut else md
    body = re.sub(r'```.*?```', lambda m: ' ' * len(m.group(0)), body, flags=re.S)
    body = re.sub(r'`[^`]*`', lambda m: ' ' * len(m.group(0)), body)
    body = re.sub(r'\[\d{1,2}(?:[,–-]\s*\d{1,2})+\]', lambda m: ' ' * len(m.group(0)), body)
    body = re.sub(r'(?:doi:|https?://|arXiv:?\s?)\S+', lambda m: ' ' * len(m.group(0)), body)
    return body


def check(md, src=None):
    """Returns (checked, fails, sourced, warnings) for the text md."""
    src = src or Sources()
    fails, sourced, n = [], [], 0
    for m in TAGGED.finditer(md):
        num, pct, spec = m.group(1), m.group(2), m.group(3)
        line = md.count('\n', 0, m.start()) + 1
        if spec.startswith('src:'):
            sourced.append(f'line {line}: {num}{pct}  <- {spec[4:].strip()}')
            continue
        n += 1
        try:
            want = evaluate(spec, src)
        except (ValueError, OSError, SyntaxError, ZeroDivisionError) as e:
            fails.append(f'line {line}: {num}{pct}  {e}')
            continue
        got, k = printed(num)
        if abs(want - got) > 0.5 * 10 ** -k + 1e-9:
            fails.append(f'line {line}: printed {num}{pct}, source gives {want:.{k + 2}f}  [{spec}]')
    body = TAGGED.sub(lambda m: ' ' * len(m.group(0)), strip_noncheck(md))
    body = re.sub(r'<!--.*?-->', lambda m: ' ' * len(m.group(0)), body, flags=re.S)
    warn = []
    for m in UNTAGGED.finditer(body):
        num, pct = m.group(1), m.group(2)
        val, k = printed(num)
        if k == 0 and not pct and (abs(val) < 1000 or 1900 <= val <= 2100):
            continue
        line = body.count('\n', 0, m.start()) + 1
        ctx = body[max(0, m.start() - 30):m.end() + 10].replace('\n', ' ').strip()
        warn.append(f'line {line}: {num}{pct}   ...{ctx}...')
    return n, fails, sourced, warn


SELFTEST = r"""
W is 0.6337<!--v:E2/primary/complex/mean/W--> per query on average; MRR falls by
−0.0205<!--v:deploy/primary/nbfnet/mean/mrr_C_minus_O--> [−0.0221<!--v:deploy/primary/nbfnet/mean/mrr_C_minus_O.lo-->,
−0.0189<!--v:deploy/primary/nbfnet/mean/mrr_C_minus_O.hi-->]. With head clustering, Δ_target is
+0.0104<!--v:E2/primary/conve-distmult/mean/delta_target/head-->. Non-leaking queries:
4,094<!--v:E2/posthoc_noleak/complex/mean/auc_O.n-->. Outranked shares run from
0.483<!--min:E2/primary/transe,conve,distmult,rescal,complex/mean/intrusion--> to
0.534<!--max:E2/primary/transe,conve,distmult,rescal,complex/mean/intrusion-->. Pairs resolved on O:
15<!--count(excl0):E2/primary/*-*/mean/delta_O-->, with 6<!--n:E2/primary/transe-conve,transe-distmult,transe-rescal,transe-complex,conve-rescal,distmult-rescal/mean/delta_mrr_O--> pairs listed.
The card says 63.4<!--card:wn18rr@exclusion.W|pct-->% of 112,199<!--card:wn18rr@exclusion.units--> synsets;
YAGO3-10's rule fits at 0.967<!--card:yago3-10@rule_diagnosis.best.jaccard-->; 1,011<!--json:../tool/library/cards/wn18rr.json@hygiene.reverse_leakage.by_relation._derivationally_related_form.leaking-->
leaking triples. The first depth bin is 0.926<!--card:wn18rr@depth_profile.by_depth[0].excluded_share--> excluded.
Amazon-Book's users Jaccard is 0.3318<!--pilot:Amazon-Book@verification#2-->; the target has
218,367<!--txt:results/wn18rr_target/summary.txt@target triples \(11 relations, synset level\) (\d+)--> triples, and
35<!--calc:100*{v:E2/posthoc_bench_test:leak/complex/0/auc_C.n}/6266-->% of queries leak.
A9 test of a wrong number: 0.6400<!--v:E2/primary/complex/mean/W--> and a wrong key 1.0<!--v:E2/primary/nomodel/mean/W-->.
Hand-checked: 9<!--src:RUN_LOG.md, hours per seed-->. Untagged: 0.5527 and 12,345 here.
"""


def selftest():
    n, fails, sourced, warn = check(SELFTEST)
    print(f'selftest: {n} tagged, {len(fails)} fail, {len(sourced)} sourced, {len(warn)} untagged')
    for f in fails:
        print('  FAIL', f)
    for w in warn:
        print('  WARN', w)
    bad_line = SELFTEST[:SELFTEST.index('A9 test')].count(chr(10)) + 1      # the two deliberate errors
    ok = (len(fails) == 2 and all(f'line {bad_line}:' in f for f in fails) and len(sourced) == 1
          and [w.split()[2] for w in warn] == ['0.5527', '12,345'])
    tex = r'$\val{-0.0057}{v:E2/primary/conve-distmult/mean/delta_O}$ and \val{35}{calc:100*{v:a}/6266}\%'
    latex_ok = val_to_tagged(tex) == ('$-0.0057<!--v:E2/primary/conve-distmult/mean/delta_O-->$ and '
                                      '35<!--calc:100*{v:a}/6266-->\\%')
    print('LaTeX \\val conversion (nested braces):', 'ok' if latex_ok else 'WRONG')
    ok = ok and latex_ok
    print('selftest', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


def val_to_tagged(text):
    """\\val{NUMBER}{TAG} -> NUMBER<!--TAG-->. The tag may hold one level of braces, as calc: tags do
    (\\val{35}{calc:100*{v:...}/6266})."""
    return re.sub(r'\\val\{([^{}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}', lambda m: f'{m.group(1)}<!--{m.group(2)}-->', text)


def latex_to_tagged(path):
    """A .tex draft as tagged text: \\input files are inlined, comments and the preamble dropped,
    \\val{NUMBER}{TAG} becomes NUMBER<!--TAG-->, and \\% becomes %. Line numbers then refer to this
    expanded text, not to the source files."""
    def expand(p):
        with open(p, encoding='utf-8') as fh:
            text = re.sub(r'(?<!\\)%[^\n]*', '', fh.read())
        return re.sub(r'\\input\{([^}]+)\}', lambda m: expand(os.path.join(os.path.dirname(path),
                      m.group(1) if m.group(1).endswith('.tex') else m.group(1) + '.tex')), text)
    text = expand(path)
    body = re.search(r'\\begin\{document\}(.*)\\end\{document\}', text, flags=re.S)
    text = body.group(1) if body else text
    text = val_to_tagged(text)
    text = re.sub(r'\\(?:cite[tp]?|ref|eqref|label|includegraphics(?:\[[^\]]*\])?|url|bibliography\w*)\{[^}]*\}', ' ', text)
    return text.replace('\\%', '%')


def main(argv):
    if argv[:1] == ['--selftest']:
        return selftest()
    path = os.path.join(P4, argv[0] if argv else os.path.join('manuscript', 'main.tex'))
    if not os.path.exists(path):
        print(f'no manuscript at {os.path.relpath(path, P4)}; run --selftest to check the checker')
        return 2
    if path.endswith('.tex'):
        md = latex_to_tagged(path)
    else:
        with open(path, encoding='utf-8') as fh:
            md = fh.read()
    n, fails, sourced, warn = check(md)
    print(f'{n} tagged numbers checked: {n - len(fails)} pass, {len(fails)} fail')
    for f in fails:
        print('  FAIL', f)
    print(f'\n{len(sourced)} numbers from outside the machine-readable sources (check by hand against the named source):')
    for s in sourced:
        print('  ', s)
    print(f'\n{len(warn)} untagged numbers (tag them or confirm they need none):')
    for w in warn:
        print('  ', w)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
