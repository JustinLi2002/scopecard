"""Offline checks for Figure 4, Tables 23-25 and Appendices L-N."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError('Run without Python optimization so all study checks are active.')
HERE = Path(__file__).resolve().parent
REF = HERE/'results'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_manifest():
    study = HERE.parents[1]
    prefix = HERE.relative_to(study).as_posix()+'/'
    entries = {}
    for row in (study/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h,name = row.split('  ',1)
        if name.startswith(prefix):
            entries[name[len(prefix):]]=h
    if not entries or any(digest(HERE/name)!=h for name,h in entries.items()):
        raise ValueError('Ranking files differ from the package manifest.')
    return entries


def equal(a,b):
    if a==b:
        return True
    try:
        return math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=1e-11)
    except (TypeError, ValueError):
        return False


def compare(out,names):
    for name in names:
        path=out/name
        original=REF/name
        if original.suffix=='.tsv':
            def read(file):
                with file.open(encoding='utf8',newline='') as f:
                    return list(csv.reader(f,delimiter='\t'))
            exp,got=read(original),read(path)
            assert len(exp)==len(got)>1 and exp[0]==got[0], name
            for i,(a,b) in enumerate(zip(exp,got)):
                assert len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b)),(name,i,a,b)
        elif original.name=='paper_numbers.json':
            exp,got=(json.loads(p.read_bytes()) for p in (original,path))
            assert exp.keys()==got.keys() and all(equal(exp[k],got[k]) for k in exp),name
        else:
            assert json.loads(original.read_bytes())==json.loads(path.read_bytes()),name
        print('Verified',name,flush=True)


def run(work, extra):
    import numpy as np
    import units
    import archive
    import controls
    from archive import dump, OUT
    if extra:
        import gowalla_common
        assert (Path(extra)/'target_files.sha256').is_file()
        assert digest(Path(extra)/'target_files.sha256')==digest(archive.ROOT/'results/gowalla_target/target_files.sha256')
        os.environ['REPLAY_GW_TARGET']=str(extra)
        with np.load(REF/'gw_pair.npz',allow_pickle=False) as z:
            np.testing.assert_allclose(units.reduced_gw(controls),z['lgcn2_minus_lgcn3'],atol=1e-12,rtol=0)
        compare(OUT,['gw_inputs.tsv'])
        print('Rebuilt the paired control from Gowalla scores for all 29,858 users.')
        return
    import case_sensitivity, ablation, coco, coco_confirm, coco_histograms, coco_replay, margin_audit
    import paired, paper_numbers, plot_margin, release_check
    for p in ['original_siglip2.npz','wn_units.npz','gw_pair.npz','coco_manifest.tsv','coco_fits.tsv','gw_contrasts.tsv']:
        shutil.copyfile(REF/p,OUT/p)
    shutil.copytree(REF/'coco_counts', OUT/'coco_counts')
    if (archive.WN/'conve_s0/score_bench_test/cells.tsv.gz').is_file():
        for v in csv.DictReader((REF/'wn_inputs.tsv').read_text(encoding='utf8').splitlines(),delimiter='\t'):
            assert digest(archive.ROOT/v['file'])==v['sha256'],v['file']
        with np.load(OUT/'wn_units.npz',allow_pickle=False) as z:
            raw=units.reduced_wn(archive.load_raw_wn())
            assert set(z.files)==set(raw)
            for k in z.files:
                np.testing.assert_array_equal(raw[k],z[k])
        print('Verified WN18RR reduced counts against the original E2 scores.',flush=True)
    else:
        assert (archive.ROOT/'results/joint_auc/paired_gaps.npz').is_file(), 'Full scorer files missing'
        print('Using the reduced WN18RR counts in the compact supplement.',flush=True)
    archive.run_bounds()
    ablation.main()
    release_check.publish(release_check.FILE)
    release_check.verify(release_check.FILE)
    compare(OUT,['wn_pairs.tsv','wn_minimal_pairs.tsv','wn_five_bands.json'])
    wnrows=controls.wn_controls()
    dump('wn_controls.tsv',wnrows)
    dump('wn_contrasts.tsv',controls.contrasts(wnrows,archive.WN_MODELS))
    paired.main()
    compare(OUT,['wn_controls.tsv','wn_contrasts.tsv','paired_checks.tsv'])
    with (OUT/'coco_manifest.tsv').open(encoding='utf8') as f:
        manifest={r['file']:r['sha256'] for r in csv.DictReader(f,delimiter='\t')}
    for m in coco.MODELS:
        p=OUT/'coco_counts'/(m+'_ranks.npz')
        assert digest(p)==manifest[p.name]
    coco.report_counts(OUT/'coco_counts')
    coco_confirm.run(OUT/'coco_counts',replay=True)
    coco_replay.attest(OUT/'coco_counts')
    coco_histograms.build()
    coco_histograms.check_table(coco_histograms.verify())
    compare(OUT,['coco_all.tsv','coco_scores.tsv','coco_identification.tsv','coco_joint.tsv','coco_five_bands.json'])
    margin_audit.audit()
    compare(OUT,['wn_sixteen_bands.json','coco_sixteen_bands.json','wn_capacities.json',
                 'wn_relation_side_caps.json','margin_pairs.tsv','margin_strata.tsv'])
    for flag in [[],['--all'],['--strata']]:
        subprocess.run([sys.executable,'-I','-S','-B','-X','utf8',str(work/'margin_check.py'),*flag],check=True)
    case_sensitivity.run(OUT)
    compare(OUT,['case_sensitivity.tsv'])
    data=paper_numbers.results()
    (OUT/'paper_numbers.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    compare(OUT,['paper_numbers.json'])
    plot_margin.main()
    assert (OUT/'margin_paper.pdf').read_bytes().startswith(b'%PDF-')
    print('Figure 4 byte match in this environment:',digest(OUT/'margin_paper.pdf')==digest(REF/'margin_paper.pdf'))
    print('Verified Figure 4 inputs, 462 comparisons, 120 sensitivity rows and',len(data),'derived quantities.')


def main():
    dest=Path(sys.argv[1]).resolve()
    extra=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None
    if dest.is_relative_to(HERE.parent):
        raise ValueError('Choose an output directory outside experiments.')
    entries=verify_manifest()
    dest.mkdir(parents=True,exist_ok=True)
    os.environ['REPLAY_EXPERIMENTS']=str(HERE.parent)
    os.environ['MPLBACKEND']='Agg'
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp)
        for name in entries:
            if name.endswith('.py') and '/' not in name:
                shutil.copyfile(HERE/name,work/name)
        (work/'results').mkdir()
        if not extra:
            subprocess.run([sys.executable,'-E','-B','-X','utf8','-m','unittest','discover','-q'],cwd=work,check=True)
        sys.path.insert(0,str(work))
        run(work,extra)
        for item in (work/'results').iterdir():
            if item.is_file() and item.suffix in ('.tsv','.pdf','.json'):
                shutil.copyfile(item,dest/item.name)
    assert verify_manifest()==entries


if __name__=='__main__':
    main()
