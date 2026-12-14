"""Compare the strongest non-math dev arm against the base on the full public panel."""

import argparse
import base64
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path


def build_worker(base_am3=None, both_arms=False, manifests=None, continuation=False):
    root = Path(__file__).resolve().parents[1]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (root / "parth/eval").glob("*.py"):
            archive.write(path, path.relative_to(root))
        archive.write(root / "scripts/score_open_slm.py", "scripts/score_open_slm.py")
        if manifests:
            for name in ("train_choice_pilot", "push_choice_pilot"):
                archive.write(root / f"scripts/{name}.py", f"scripts/{name}.py")
            archive.writestr("scripts/__init__.py", "")
        # Keep Kaggle's installed CUDA build of torch.
        deps = (root / "requirements-eval.txt").read_text().splitlines()
        archive.writestr("requirements.txt", "\n".join(dep for dep in deps if not dep.startswith("torch==")))
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    return f"""
import base64, io, os, sys, subprocess, zipfile, json, hashlib
from pathlib import Path
root = Path('/tmp/parth-public')
if '--score' not in sys.argv:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(root)
output = Path('/kaggle/working')
manifests = {manifests!r}
continuation = {continuation!r}
arms = ('near','balanced') if continuation == 'quant' else ('replay','mixed')
if len(sys.argv) == 3 and sys.argv[1] == '--score':
    sys.path.insert(0, str(root))
    tag = sys.argv[2]
    model = os.environ['PARTH_WEIGHTS']
    if manifests:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from scripts.train_choice_pilot import fit, validate
        torch.manual_seed(17)
        data = json.loads(Path(os.environ['PARTH_CHOICES']).read_text())
        net = AutoModelForCausalLM.from_pretrained(model,local_files_only=True,dtype=torch.float32).to('cuda')
        tokenizer = AutoTokenizer.from_pretrained(model,local_files_only=True)
        if continuation:
            parent_tag = Path(model).name
            parent = json.loads((Path(model).parent/(parent_tag+'-results.json')).read_text())
            if parent != data['parent'] or len(data[arms[0]]) != len(data[arms[1]]):
                raise ValueError('Unexpected parent or unmatched training counts')
            data['train'] = data[tag]
        fit(net,data['train'],'rank' if continuation else tag,5e-6,8)
        hits = validate(net,data['dev'],8)
        model = str(output/tag)
        net.save_pretrained(model)
        tokenizer.save_pretrained(model)
        (output/(tag+'-dev.json')).write_text(json.dumps(hits))
        print('PARTH_DEV '+json.dumps(dict(inputs=manifests,train=len(data['train']),
              hits={{tag:{{k:sum(v) for k,v in hits.items()}}}})),flush=True)
        del net, data, tokenizer
        torch.cuda.empty_cache()
    from parth.eval.runner import LM_TASKS, item_hits, simple_evaluate
    from parth.eval.arithmark import run_arithmark
    from parth.eval.scoring import leaderboard_scores
    from scripts.score_open_slm import project
    import gc, torch
    from importlib.metadata import version
    result = simple_evaluate(model='hf', model_args={{'pretrained':model, 'dtype':'float32'}},
        tasks=list(LM_TASKS), num_fewshot=0, device='cuda', batch_size=32, log_samples=True, bootstrap_iters=0)
    metrics = {{task:result['results'][task]['acc_norm,none']*100 for task in LM_TASKS}}
    counts = dict(arc_easy=2376,arc_challenge=1172,hellaswag=10042,piqa=1838)
    items = {{task:item_hits(result['samples'][task],lambda r:r['doc_hash'],lambda r:r['acc_norm'],
              counts[task],metrics[task]) for task in LM_TASKS}}
    del result
    gc.collect()
    torch.cuda.empty_cache()
    report = dict(checkpoint=tag,limit=None,num_fewshot=0,ranked_dtype='float32',metrics=metrics,
                  samples=counts,projection=project(metrics),lm_eval_version=version('lm-eval'),torch=torch.__version__)
    def save():
        if continuation:
            prior = json.loads((Path(os.environ['PARTH_WEIGHTS']).parent/(parent_tag+'-items.json')).read_text())
            paired = {{}}
            for task, hits in items.items():
                if hits.keys() == prior[task].keys():
                    gains = sum(v > prior[task][k] for k,v in hits.items())
                    losses = sum(v < prior[task][k] for k,v in hits.items())
                    paired[task] = dict(gains=gains,losses=losses)
            report['paired_vs_v3' if continuation == 'quant' else 'paired_vs_v2'] = paired
        print('PARTH_RESULT '+json.dumps(report),flush=True)
        (output/(tag+'-results.json')).write_text(json.dumps(report))
        (output/(tag+'-items.json')).write_text(json.dumps(items))
    save()
    reference_score = {base_am3!r}
    if tag == 'base' and reference_score is not None:
        metrics['arithmark3'] = reference_score
        counts['arithmark3'] = 1000
        report['arithmark3_source'] = 'local CPU FP32'
        report['legacy'] = leaderboard_scores(metrics)
        save()
        sys.exit(0)
    try:
        am = run_arithmark('arithmark3',model,'cuda',None,False,predictions=True)
        metrics['arithmark3'] = am['acc_norm']
        counts['arithmark3'] = am['total']
        items['arithmark3'] = item_hits(am['predictions'],lambda r:str(r['id']),
            lambda r:r['normalized_prediction']==r['label'],1000,am['acc_norm'])
        report['legacy'] = leaderboard_scores(metrics)
        save()
    except Exception:
        import traceback
        traceback.print_exc()
else:
    mounts = Path('/kaggle/input')
    if manifests:
        sys.path.insert(0, str(root))
        from scripts.push_choice_pilot import fingerprint, verify
        paths = {{fingerprint(p):p.parent for p in mounts.rglob('checksums.json')}}
        for d in manifests:
            verify(paths[d],d)
        if continuation:
            choices = paths[manifests[0]]
            parent_tag = 'mixed' if continuation == 'quant' else 'rank'
            parent, = mounts.rglob(parent_tag+'-results.json')
            base = parent.parent/parent_tag
            targets = [(tag,base) for tag in arms]
        else:
            base, choices = [paths[d] for d in manifests]
            targets = [(tag,base) for tag in ('ce','rank')]
        os.environ['PARTH_CHOICES'] = str(choices/'choices.json')
    else:
        pointer, = mounts.rglob('checksums.json')
        paired, = mounts.rglob('paired.json')
        dev = json.loads(paired.read_text())
        assert hashlib.sha256(pointer.read_bytes()).hexdigest()==dev['inputs']
        summary = {{tag:{{task:sum(vals) for task,vals in dev[tag].items()}} for tag in ('base','ce','rank')}}
        print('PARTH_DEV '+json.dumps(dict(inputs=dev['inputs'],hits=summary)),flush=True)
        def correct(tag):
            return sum(sum(vals) for task,vals in dev[tag].items() if task!='math')
        best = max(['ce','rank'],key=correct)
        print('Selected',best,correct(best),'baseline',correct('base'),flush=True)
        targets = [('base',pointer.parent),(best,paired.parent/best)]
        if {both_arms!r}:
            targets = [(tag,paired.parent/tag) for tag in ('ce','rank')]
    subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(root/'requirements.txt')],check=True)
    jobs=[]
    for gpu,(tag,path) in enumerate(targets):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PARTH_WEIGHTS=str(path),
                   HF_HOME='/tmp/hfcache'+str(gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',
                   TQDM_DISABLE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
        jobs.append(subprocess.Popen([sys.executable,'-u',__file__,'--score',tag],env=env))
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(codes)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel")
    parser.add_argument("dataset")
    parser.add_argument("pilot")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-am3", type=Path, help="Full reference run for the same base weights")
    mode.add_argument("--both-arms", action="store_true", help="Evaluate both trained models when the base was already scored")
    mode.add_argument("--train", nargs=2, type=Path, metavar=("BASE_DIR", "CHOICES_DIR"),
                      help="Train and evaluate both arms. Supply the choices dataset slug in place of the pilot kernel.")
    mode.add_argument("--continue-rank", type=Path, help="Matched replay and fresh ranking from pilot outputs")
    mode.add_argument("--quant", type=Path, help="Compare arithmetic distractors from the mixed v3 checkpoint")
    args = parser.parse_args()
    score = None
    if args.base_am3:
        data = json.loads(args.base_am3.read_text())
        if data["total"] != 1000 or len(data["predictions"]) != 1000:
            parser.error("Expected all 1,000 ArithMark-3 items")
        score = sum(p["normalized_prediction"] == p["label"] for p in data["predictions"]) / 10
        if abs(score - data["acc_norm"]) > 1e-9:
            parser.error("ArithMark-3 items disagree with reported accuracy")
    manifests = None
    if args.train or args.continue_rank or args.quant:
        from scripts.push_choice_pilot import fingerprint, verify

        inputs = args.train or [args.continue_rank or args.quant]
        manifests = [fingerprint(path / "checksums.json") for path in inputs]
        for path, digest in zip(inputs, manifests, strict=True):
            verify(path, digest)
    worker = build_worker(score, args.both_arms, manifests, 'quant' if args.quant else args.continue_rank is not None)
    compile(worker, "evaluate.py", "exec")
    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "evaluate.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [args.dataset, args.pilot] if args.train else [args.dataset],
        "kernel_sources": [] if args.train else [args.pilot],
        "competition_sources": [],
    }
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp) / "evaluate.py").write_text(worker)
        (Path(temp) / "kernel-metadata.json").write_text(json.dumps(metadata))
        subprocess.run(
            ["kaggle", "kernels", "push", "-p", temp, "--accelerator", "NvidiaTeslaT4", "-t", "3600"], check=True
        )


if __name__ == "__main__":
    main()
