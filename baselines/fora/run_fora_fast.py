#!/usr/bin/env python3
"""FORA with both measurement settings in one pass, and faster scheduling than run_fora.py.

The model code, inputs and decoding settings are run_fora.py's: prepare, the official CADS command, the orientation
check and FORA's ct_pipeline stages, called in the order of inference/ct/infer.py.

Measurement settings (`--modes on,off`):
  * off: the paper's CT-RATE report rows (`--measurements off`), arm `fora`.
  * on: FORA's default `--measurements on` (CADS anatomy measurements + seven lesion calipers as writer input), arm
    `fora_meas`.
  Both share CADS, extract, classify, plan and the evidence extent (all identical for the two settings). Then each
  setting runs exactly the official sequence: 'on' first in the untouched work dir, then 'off'. The writer inputs that
  differ (loc/, ftok/, study_meas.json, measurement_text.json) are kept apart per setting, and each setting gets its own
  writer call.

Why the scheduling differs: on one worker per GPU, about 60% of each CT-RATE chunk went to CADS. CADS is a strictly
sequential per-image loop: preprocess, 9 task models, TPTBox post-processing and restore to the native grid, mostly
on one CPU core. Another 30% went to stage A. The GPU was mostly idle and the 384-core host about 2% busy.

What changes:
  * CADS of a chunk runs as several concurrent `predict_images.py` processes, each on a group of whole studies. CADS
    handles every image independently, so the masks are the same as with one process. Every series is then checked
    for all 9 part files and no CADS *_ERROR.log. A failed study is re-run once on its own, then recorded as failed.
  * Several workers share each GPU through gpu_budget.py: CADS processes, stage A (per study) and the writer (per
    chunk) reserve GPU memory before they start.
    - The writer's reservation leaves no room for a stage A or a CADS process beside it, so its peak (~74 GiB) never
      shares the card with another phase's peak.
    - Waiting writers have priority.
  * CADS reservations adapt: each CADS process's GPU memory is read from nvidia-smi, and the reservation rises to
    1.15x the largest peak seen.
  * A writer OOM is first retried at the full token budget (twice, 60 s apart) before FORA's token-cap fallback.
  * The phrase-ban check during decoding is vectorised (fast_bans.py). Its scores are bit-identical to transformers'
    own loop over the 702 banned sequences (test_fast_bans.py); `--slow-bans` keeps the original.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_fora as rf  # noqa: E402
from gpu_budget import Budget, NoBudget  # noqa: E402

log = rf.log
CADS_TASKS = list(range(551, 560))


def gpu_proc_mib(pid: int):
    """GPU memory (MiB) used by one process, from nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return None
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 2 and f[0] == str(pid) and f[1].isdigit():
            return int(f[1])
    return None


def series_ok(d: Path, name: str):
    """(ok, reason) for one CADS output dir."""
    if not d.is_dir():
        return False, "no output dir"
    if (d / f"{name}_ERROR.log").exists():
        return False, (d / f"{name}_ERROR.log").read_text(errors="replace")[-600:]
    missing = [t for t in CADS_TASKS if not (d / f"{name}_part_{t}.nii.gz").exists()]
    return (not missing), (f"missing parts {missing}" if missing else "")


class FastRunner(rf.Runner):
    def __init__(self, a, budget):
        super().__init__(a)
        self.budget = budget
        self.cads_gib = a.cads_gib
        self.cads_peak = 0.0
        self.cads_seen = 0
        self._mu = threading.Lock()

    # CADS ---------------------------------------------------------------------------------------------------------
    def _cads_group(self, group, root: Path, gib: float | None):
        """One predict_images.py process over `group` [(unit, work, data)]. Returns {sid: (ok, reason)}."""
        if root.exists():
            shutil.rmtree(root)
        cin, cout = root / "in", root / "out"
        cin.mkdir(parents=True)
        cout.mkdir()
        names = {}
        for u, work, data in group:
            names[u["sid"]] = []
            for s in data["series"]:
                name = "%s__series%03d" % (data["study_id"], s["index"])
                (cin / (name + ".nii.gz")).symlink_to(s["raw"])
                names[u["sid"]].append(name)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        cmd = [os.environ["CADS_PY"], str(Path(os.environ["CADS_REPO"]) / "cads/scripts/predict_images.py"),
               "-in", str(cin), "-out", str(cout), *self.config["cads"]["args"]]
        n = sum(len(v) for v in names.values())
        gib = gib or self.cads_gib                              # current (adapted) reservation when the group starts
        with self.budget.hold(gib, f"cads {self.a.tag}") as waited:
            t = time.time()
            proc = subprocess.Popen(cmd, env=env)
            peak = 0
            while proc.poll() is None:
                m = gpu_proc_mib(proc.pid)
                peak = max(peak, m or 0)
                time.sleep(10)
            rc = proc.returncode
        peak_gib = peak / 1024
        with self._mu:
            if peak > 0:
                self.cads_peak = max(self.cads_peak, peak_gib)
                self.cads_seen += 1
            # rises at once to cover any peak; after 3 measured processes it may also come down (never below 6 GiB)
            fit = round(1.2 * self.cads_peak + 1.0, 1)
            new = max(self.cads_gib, fit) if self.cads_seen < 3 else max(6.0, fit)
            if self.cads_seen and abs(new - self.cads_gib) >= 0.5:
                log(f"CADS reservation {self.cads_gib} -> {new} GiB (largest peak {self.cads_peak:.1f} GiB "
                    f"over {self.cads_seen} processes)")
                self.cads_gib = new
        log(f"CADS {root.name}: {len(group)} studies / {n} series, rc={rc}, {time.time() - t:.0f}s "
            f"(waited {waited:.0f}s), GPU peak {peak_gib:.1f} GiB")
        res = {}
        for u, work, data in group:
            (work / "cads_out").mkdir(exist_ok=True)
            oks = []
            for name in names[u["sid"]]:
                ok, why = series_ok(cout / name, name)
                oks.append((ok, why))
            if all(ok for ok, _ in oks):
                for name in names[u["sid"]]:
                    dst = work / "cads_out" / name
                    if dst.exists():
                        shutil.rmtree(dst)
                    os.replace(cout / name, dst)
                res[u["sid"]] = (True, "")
            else:
                res[u["sid"]] = (False, f"rc={rc}; " + "; ".join(w for ok, w in oks if not ok))
        shutil.rmtree(root, ignore_errors=True)
        return res

    def cads(self, prepared, chunk_id):
        """CADS for the chunk in concurrent groups of whole studies. Returns {sid: error} for studies that failed."""
        groups, cur, ns = [], [], 0
        for item in prepared:
            k = len(item[2]["series"])
            if cur and ns + k > self.a.cads_group:
                groups.append(cur)
                cur, ns = [], 0
            cur.append(item)
            ns += k
        if cur:
            groups.append(cur)
        base = self.a.work_root / "_cads"
        t = time.time()
        with ThreadPoolExecutor(max_workers=self.a.cads_procs) as ex:
            futs = [ex.submit(self._cads_group, g, base / f"{chunk_id}_g{i}", None) for i, g in enumerate(groups)]
            res = {}
            for f in futs:
                res.update(f.result())
        bad = [item for item in prepared if not res[item[0]["sid"]][0]]
        for item in bad:                                       # one retry, alone, with extra headroom
            sid = item[0]["sid"]
            log(f"CADS retry {sid}: {res[sid][1][:300]}")
            res.update(self._cads_group([item], base / f"{chunk_id}_retry_{sid}", max(28.0, 1.5 * self.cads_gib)))
        log(f"CADS chunk {chunk_id}: {len(prepared)} studies / "
            f"{sum(len(d['series']) for _, _, d in prepared)} series in {len(groups)} groups, {time.time() - t:.0f}s")
        return {sid: why for sid, (ok, why) in res.items() if not ok}

    # A with one or both measurement settings -----------------------------------------------------------------------
    def stage_a_modes(self, unit, work, data, modes):
        """Shared: orientation check, extract, classify, plan. Then per setting (on first, then off), exactly the
        official infer.py sequence: anatomy_measurements / no_measurements -> evidence(with_measurements). The writer
        inputs that depend on the setting (loc/, ftok/, study_meas.json, measurement_text.json) are set aside per
        setting in work/_mode_<m>/. The evidence extent (computed before the calipers) is shared."""
        P, assets = self.P, self.assets
        import ct_inputs
        t = time.time()
        orient = rf.cads_checks(work, data)
        ct_inputs.save_json(work / "orientation.json", orient)
        hus = [s["aorta_median_hu"] for s in orient["series"] if s["aorta_median_hu"] is not None]
        aorta = max(hus) if hus else None
        if unit.get("zfix"):
            data["study_type_ids"] = [rf.CHEST_CONTRAST if aorta is not None and aorta > rf.AORTA_CONTRAST_HU
                                      else rf.CHEST_NONCONTRAST]
            ct_inputs.save_json(work / "input.json", data)
        self.reset_peak()
        P.set_numerics("classifier", assets)
        config_path, mil_config = P.mil_config(assets, work)
        case = P.extract(data, work, assets, mil_config, self.device)
        logits, labels = P.classify(case, work, assets, mil_config, self.device)
        calibration = json.loads(assets.calibration.read_text())
        assert labels == calibration["labels"], "Calibration / MIL label order mismatch"
        selection, probs = P.plan_selection(assets, labels, logits)
        targets = sorted(set(selection.confident) | set(selection.possible))
        uid = data["study_id"]
        branch = {}
        for m in sorted(modes, key=lambda x: x != "on"):           # 'on' first, in the untouched work dir
            tm = time.time()
            try:
                anatomy = P.anatomy_measurements(work, assets, targets) if m == "on" else None
                if anatomy is None:
                    P.no_measurements(work, uid)
                P.evidence(work, config_path, assets, targets, labels, uid, self.device, with_measurements=m == "on")
                P.cleanup_gpu()
                lesion_path = work / "calipers/measurements.json"
                mo = None if anatomy is None else dict(
                    records=anatomy["records"], reference=anatomy.get("ref", {}), errors=anatomy["err"],
                    lesions=json.loads(lesion_path.read_text()) if lesion_path.exists() else [])
                snap = work / f"_mode_{m}"
                if snap.exists():
                    shutil.rmtree(snap)
                snap.mkdir()
                for name in ("loc", "ftok"):
                    if (work / name).exists():
                        os.replace(work / name, snap / name)
                for name in ("study_meas.json", "measurement_text.json"):
                    shutil.copy2(work / name, snap / name)
                branch[m] = dict(measurements_output=mo, seconds=round(time.time() - tm, 1))
            except Exception as e:  # noqa: BLE001
                branch[m] = dict(error=e, trace=traceback.format_exc())
                P.cleanup_gpu()
        region_names = json.loads(assets.region_names.read_text())
        result = dict(schema_version="fora-ct-inference/1", study_id=uid, model=self.config["model"],
                      models=self.config["models"], study_type_ids=data["study_type_ids"], warnings=data["warnings"],
                      windows=[dict(series=v["series"], **v["window"], body_tokens=v["n_tokens"]) for v in case["views"]],
                      findings=[dict(index=i, name=n, raw_logit=float(logits[i]), probability=float(probs[i]),
                                     confident=i in set(selection.confident), possible=i in set(selection.possible))
                                for i, n in enumerate(labels)],
                      plan=dict(confident=[labels[i] for i in selection.confident],
                                possible=[labels[i] for i in selection.possible]),
                      evidence=P.evidence_foci(work, labels, region_names, case["views"]),
                      orientation=orient, aorta_median_hu=aorta)
        return dict(case=case, config_path=config_path, logits=logits, labels=labels, result=result, branch=branch,
                    seconds_a=round(time.time() - t, 1), peak_a_gib=self.peak())

    def stage_b_mode(self, work, data, st, m):
        """The writer on setting m's inputs (swapped into place, then set aside again)."""
        snap = work / f"_mode_{m}"
        for name in ("loc", "ftok", "evidence_images"):
            if (work / name).exists():
                shutil.rmtree(work / name)
        for name in ("loc", "ftok"):
            if (snap / name).exists():
                os.replace(snap / name, work / name)
        for name in ("study_meas.json", "measurement_text.json"):
            shutil.copy2(snap / name, work / name)
        try:
            return self.stage_b(work, data, st)
        finally:
            for name in ("loc", "ftok", "evidence_images"):
                if (work / name).exists():
                    os.replace(work / name, snap / name)

    # B with the same-budget OOM retries ----------------------------------------------------------------------------
    def stage_b(self, work, data, st):
        P, torch = self.P, self.torch
        t = time.time()
        P.set_numerics("writer", self.assets)
        self.reset_peak()
        caps = [0] * (1 + self.a.oom_same_retries) + list(self.a.oom_token_caps)
        rep = None
        for i, cap in enumerate(caps):
            try:
                with torch.inference_mode():
                    rep = P.report(data, st["case"], work, st["config_path"], self.assets, st["logits"], st["labels"],
                                   self.device, cap, rf.OPENER, rf.BAN)
                break
            except torch.OutOfMemoryError:
                log(f"{data['study_id']}: writer OOM at token_cap={cap} (attempt {i + 1}/{len(caps)})")
                P.cleanup_gpu()
                if cap == 0 and i < self.a.oom_same_retries:
                    time.sleep(60)
        if rep is None:
            raise torch.OutOfMemoryError(f"writer OOM at every attempt {caps}")
        if rep["optimizer_step"] != self.config["models"]["writer_dpo_step"]:
            raise RuntimeError("Writer checkpoint step differs from the configuration")
        return rep, round(time.time() - t, 1), self.peak()


MODE_ARM = {"off": "fora", "on": "fora_meas"}


def run(a):
    units = rf.ctrate_units() if a.cohort == "ctrate" else rf.inhouse_units()
    if a.studies:
        want = set(a.studies.split(","))
        units = [u for u in units if u["volume"] in want or u["sid"] in want]
    modes = [m for m in a.modes.split(",") if m]
    assert set(modes) <= {"on", "off"} and modes, a.modes
    out = {"off": a.out_dir, "on": a.out_dir_meas}
    res_dir = {"off": a.results_dir, "on": a.results_dir_meas}
    writers = {m: rf.ctrate.ReportWriter(out[m], MODE_ARM[m], tag=a.tag) for m in modes}
    failed = {m: out[m] / "parts" / f"{a.tag}.failed.jsonl" for m in modes}
    nfail = {m: {} for m in modes}
    for m in modes:
        for p in sorted((out[m] / "parts").glob("*.failed.jsonl")):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                nfail[m][r["VolumeName"]] = nfail[m].get(r["VolumeName"], 0) + 1
    need = {}
    for m in modes:
        todo_m = set(writers[m].todo([u["volume"] for u in units]))
        for u in units:
            if u["volume"] in todo_m and nfail[m].get(u["volume"], 0) < a.max_failures:
                need.setdefault(u["volume"], []).append(m)
    todo = [dict(u, modes=need[u["volume"]]) for u in units if u["volume"] in need]
    log(f"{a.cohort} {a.tag}: {len(units)} units, modes {modes}: {len(todo)} to run "
        f"({sum(len(u['modes']) == 2 for u in todo)} both, "
        + ", ".join(f"{sum(u['modes'] == [m] for u in todo)} {m} only" for m in modes) + ")")
    if not todo:
        for w in writers.values():
            w.close()
        return 0
    a.claim_dir.mkdir(parents=True, exist_ok=True)
    a.work_root.mkdir(parents=True, exist_ok=True)
    (a.work_root / "_studies").mkdir(exist_ok=True)
    for m in modes:
        res_dir[m].mkdir(parents=True, exist_ok=True)
    budget = Budget(a.budget) if a.budget else NoBudget()
    with budget.hold(a.base_gib, f"base {a.tag}"):              # CUDA context + small residues, for the worker's life
        return _loop(a, todo, writers, failed, res_dir, budget)


def _loop(a, todo, writers, failed, res_dir, budget):
    R = FastRunner(a, budget)
    n_fail = 0

    def fail(u, modes, stage, e, trace=None):
        nonlocal n_fail
        n_fail += 1
        log(f"FAILED {u['volume']} [{','.join(modes)}] at {stage}: {type(e).__name__}: {str(e)[:300]}")
        for m in modes:
            with open(failed[m], "a") as f:
                f.write(json.dumps(dict(VolumeName=u["volume"], sid=u["sid"], stage=stage, measurements=m,
                                        error=f"{type(e).__name__}: {e}", trace=(trace or traceback.format_exc())[-4000:],
                                        time=time.strftime("%FT%T"))) + "\n")
        R.P.cleanup_gpu()

    def chunks():
        pending = list(todo)
        while pending:
            got = []
            while pending and len(got) < a.chunk:
                u = pending.pop(0)
                try:
                    os.mkdir(a.claim_dir / u["sid"])
                    got.append(u)
                except FileExistsError:
                    pass
            if got:
                yield got

    for ci, chunk in enumerate(chunks()):
        chunk_id = f"{a.tag}_{ci:05d}"
        prepared, staged = [], []
        for u in chunk:
            try:
                work, data = R.prepare(u)
                prepared.append((u, work, data))
            except Exception as e:  # noqa: BLE001
                fail(u, u["modes"], "prepare", e)
        if prepared:
            try:
                bad = R.cads(prepared, chunk_id)
            except Exception as e:  # noqa: BLE001
                bad = {u["sid"]: f"{type(e).__name__}: {e}" for u, _, _ in prepared}
            for u, _, _ in prepared:
                if u["sid"] in bad:
                    fail(u, u["modes"], "cads", RuntimeError(bad[u["sid"]]), trace=bad[u["sid"]])
            prepared = [p for p in prepared if p[0]["sid"] not in bad]
        for u, work, data in prepared:
            try:
                with budget.hold(a.a_gib, f"stage_a {a.tag}"):
                    st = R.stage_a_modes(u, work, data, u["modes"])
                for m, br in st["branch"].items():
                    if "error" in br:
                        fail(u, [m], f"measurements_{m}", br["error"], trace=br["trace"])
                if any("error" not in br for br in st["branch"].values()):
                    staged.append((u, work, data, st))
            except Exception as e:  # noqa: BLE001
                fail(u, u["modes"], "stage_a", e)
        if staged:
            with budget.hold(a.writer_gib, f"writer {a.tag}", priority=True) as waited:
                if waited > 5:
                    log(f"writer slot after {waited:.0f}s")
                for u, work, data, st in staged:
                    for m in sorted(st["branch"], key=lambda x: x != "on"):
                        br = st["branch"][m]
                        if "error" in br:
                            continue
                        try:
                            rep, sec_b, peak_b = R.stage_b_mode(work, data, st, m)
                            mo = br["measurements_output"]
                            result = dict(st["result"], measurements=m, measurements_output=mo, report=rep,
                                          seconds_a=st["seconds_a"], seconds_meas=br["seconds"], seconds_b=sec_b,
                                          peak_a_gib=st["peak_a_gib"], peak_b_gib=peak_b)
                            (res_dir[m] / (u["sid"] + ".json")).write_text(json.dumps(result, ensure_ascii=False) + "\n")
                            writers[m].write(
                                u["volume"], rep["text"], raw=None, study_id=u["sid"], n_series=len(data["series"]),
                                measurements=m, study_type_ids=data["study_type_ids"],
                                aorta_median_hu=st["result"]["aorta_median_hu"],
                                orientation_ok=st["result"]["orientation"]["ok"],
                                orientation=[s["checks"] for s in st["result"]["orientation"]["series"]],
                                n_confident=len(st["result"]["plan"]["confident"]),
                                n_possible=len(st["result"]["plan"]["possible"]),
                                n_anatomy_records=None if mo is None else len(mo["records"]),
                                n_lesion_measurements=None if mo is None else len(mo["lesions"]),
                                visual_tokens=rep["visual_tokens"], total_visual_tokens=rep["total_visual_tokens"],
                                token_cap=rep["token_cap"], new_tokens=rep["new_tokens"], truncated=rep["truncated"],
                                seed=rep["decoding"]["seed"], seconds_a=st["seconds_a"], seconds_meas=br["seconds"],
                                seconds_b=sec_b, peak_a_gib=st["peak_a_gib"], peak_b_gib=peak_b,
                                warnings=data["warnings"], scheduler="fast")
                            log(f"{u['volume']} [{m}] ({u['sid']}, {len(data['series'])} series): A {st['seconds_a']}s"
                                f"/{st['peak_a_gib']}G +{br['seconds']}s B {sec_b}s/{peak_b}G tokens {rep['new_tokens']} "
                                f"({1000 * sec_b / max(rep['new_tokens'], 1):.0f} ms/token) "
                                f"orient_ok={st['result']['orientation']['ok']}"
                                + ("" if mo is None else f" anatomy {len(mo['records'])} lesions {len(mo['lesions'])}"))
                        except Exception as e:  # noqa: BLE001
                            fail(u, [m], "stage_b", e)
                    if not a.keep_work:
                        R.cleanup_work(work)
                R.free_writer()
        for u, work, _ in prepared:
            if not a.keep_work and work.exists():
                R.cleanup_work(work)
    for w in writers.values():
        w.close()
    log(f"{a.cohort} {a.tag}: finished, {n_fail} failed this run")
    return 1 if n_fail else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", choices=["ctrate", "inhouse"], required=True)
    ap.add_argument("--studies", default=None, help="comma-separated VolumeNames or study ids")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--modes", default="on,off", help="measurement settings to produce: on, off or on,off")
    ap.add_argument("--out-dir", type=Path, required=True, help="measurements off (arm fora)")
    ap.add_argument("--out-dir-meas", type=Path, required=True, help="measurements on (arm fora_meas)")
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--results-dir-meas", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--claim-dir", type=Path, required=True)
    ap.add_argument("--budget", type=Path, default=None, help="gpu_budget.py state file of this GPU")
    ap.add_argument("--chunk", type=int, default=12)
    ap.add_argument("--cads-procs", type=int, default=2, help="concurrent CADS processes per worker")
    ap.add_argument("--cads-group", type=int, default=3, help="series per CADS process (whole studies)")
    ap.add_argument("--cads-gib", type=float, default=16.0, help="initial CADS reservation (adapts)")
    ap.add_argument("--a-gib", type=float, default=15.0, help="stage A reservation (largest peak so far 12.7 GiB)")
    ap.add_argument("--writer-gib", type=float, default=76.0, help="writer reservation (largest peak so far 73.8 GiB)")
    ap.add_argument("--base-gib", type=float, default=2.0, help="per-worker CUDA context + residues")
    ap.add_argument("--oom-same-retries", type=int, default=2)
    ap.add_argument("--oom-token-caps", type=lambda s: [int(x) for x in s.split(",") if x], default=[])
    ap.add_argument("--max-failures", type=int, default=2)
    ap.add_argument("--slow-bans", action="store_true", help="keep transformers' original ban-list loop")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    if not a.slow_bans:
        import fast_bans
        fast_bans.install()
    sys.exit(run(a))


if __name__ == "__main__":
    main()
