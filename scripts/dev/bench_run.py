"""Score word timing against a human reference. usage: bench_run.py <project_root> <song_dir> <label> [jitter]"""
import sys, pickle, copy, random, logging
from pathlib import Path
root, song, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
jitter = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
sys.path.insert(0, str(root / "src"))
logging.basicConfig(level=logging.WARNING)
import numpy as np
from backend.lyrics.models import LyricsLine
from backend.vocal_activity import VocalEnvelope
from backend.alignment.engines.external_fa import SOFAEngine, HubertFAEngine
from backend.alignment.engines.mms_ctc import MmsCtcEngine
from backend.alignment.base import AlignmentContext
from backend.alignment.router import AlignmentRouter
from backend.pipeline_config import ProcessingConfig
from backend.lyrics.postprocess import finalize_lines
from backend.lyrics.timing import estimate_global_offset, line_activity_spans
from backend.aligner import LyricsAligner

ref = [l for l in pickle.loads((song / "ref.pkl").read_bytes()) if l.words]
vocal = str(song / "vocal.wav")
env = VocalEnvelope.from_file(vocal)
est = estimate_global_offset(line_activity_spans(ref), env)
rng = random.Random(7)
inp = [LyricsLine(text=" ".join(w.text for w in l.words), start=round(max(0, l.start + rng.uniform(-jitter, jitter)), 3),
                  end=None, agent=l.agent) for l in ref]


def score(name, out):
    errs, ends = [], []
    bylen = {}
    for r, o in zip(ref, out):
        if not o.words or len(o.words) != len(r.words):
            continue
        for rw, ow in zip(r.words, o.words):
            errs.append(ow.start - rw.start)
        ends.append(o.words[-1].end - r.words[-1].end)
    e = np.array(errs); a = np.abs(e); en = np.array(ends)
    print(f"{label:18s} {name:14s} n={len(e):3d} |start err| med={np.median(a)*1000:4.0f}ms mean={a.mean()*1000:4.0f}ms "
          f"signed mean={e.mean()*1000:+4.0f}ms  <100ms={np.mean(a<0.1):.0%} <250ms={np.mean(a<0.25):.0%} "
          f"| last-word end err med={np.median(en)*1000:+4.0f}ms p90|.|={np.percentile(np.abs(en),90)*1000:4.0f}ms")


mms = MmsCtcEngine(lambda: LyricsAligner())
cfg = ProcessingConfig.from_value(1)
ctx = AlignmentContext(vocal_path=vocal, config=cfg, env=env, language="en")
print(f"[{song.name}] ref-vs-stem offset {est.offset:+.2f}s (confident={est.confident}); jitter ±{jitter}s")
for engine_name, engines in ((() if "--decompose" in sys.argv else (("sofa", [SOFAEngine()]), ("mms", [])))):
    router = AlignmentRouter(engines + [mms], fallback=mms)
    res = router.align(copy.deepcopy(inp), ctx)
    score(f"{engine_name}+route", res.lines)
    score(f"{engine_name}+route+final", finalize_lines(copy.deepcopy(res.lines), env=env, resegment=False))

if "--decompose" in sys.argv:
    from backend.alignment.stretch import enforce_onset_support
    prepared = AlignmentRouter._correct_offset(copy.deepcopy(inp), ctx)
    import os
    if os.environ.get("SILPAD"): SOFAEngine.SILENCE_PAD = float(os.environ["SILPAD"])
    if os.environ.get("PAD"): SOFAEngine.PAD = float(os.environ["PAD"])
    label = label + f" sil={SOFAEngine.SILENCE_PAD} pad={SOFAEngine.PAD}"
    for name, eng in (("sofa", SOFAEngine()),):
        try:
            raw = eng.align(copy.deepcopy(prepared), ctx)
        except Exception as e:
            print(name, "failed", e); continue
        score(f"{name} raw", raw)
        st, rep = enforce_onset_support(copy.deepcopy(raw), env)
        score(f"{name} +stretch", st)
        pickle.dump(raw, open(song / f"raw_{name}_{label}.pkl", "wb"))

if "--combo" in sys.argv:
    from backend.lyrics.alignment_check import check_and_repair
    from backend.lyrics.timing import line_activity_spans as las
    from backend.alignment.router import RouteResult
    prepared = AlignmentRouter._correct_offset(copy.deepcopy(inp), ctx)
    spans = las(prepared)
    raw = SOFAEngine().align(copy.deepcopy(prepared), ctx)
    score("sofa raw", raw)
    rep, r = check_and_repair(copy.deepcopy(raw), env, spans)
    score("sofa+check", rep)
    mm = mms.align(copy.deepcopy(prepared), ctx)
    score("mms", mm)
    rr = RouteResult(lines=[])
    score("merge(sofa,mms)", AlignmentRouter._merge_best([("sofa", raw), ("mms", mm)], env, rr)); print("   ", rr.notes)
    rr = RouteResult(lines=[])
    score("merge(sofa+chk,mms)", AlignmentRouter._merge_best([("sofa", rep), ("mms", mm)], env, rr)); print("   ", rr.notes)
    pickle.dump((raw, rep, mm), open(song / "combo.pkl", "wb"))
