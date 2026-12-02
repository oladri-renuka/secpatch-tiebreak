"""Execution ground truth: run each candidate through SecRepoBench's own evaluator.

We do not re-implement the evaluator. For each candidate we lay out the files SecRepoBench
expects, then call its functions unchanged:

  tools/evaler.py  setup()          writes the patched file and the two docker scripts
                                    (`arvo compile` + `arvo run` on the PoC; project unit tests)
  tools/evaler.py  proc_runner()    runs a script with SecRepoBench's 3000 s timeout and 50 MB
                                    output cap, then removes the container
  tools/evaler.py  parse_testcase() 'pass' / 'crash' / error (compile error etc.)
  tools/evaler.py  parse_unittest() per-test pass/fail from the project's own test output
  tools/report_analyzer.py rule:    secure-pass = testcase == 'pass' AND every unit test that
                                    passes on the developer's secure code also passes here

The one change is scheduling: the unit-test container only runs when the PoC container
returned 'pass'. Under the analyzer rule above, any other PoC outcome already makes
secure-pass 0, so skipping it changes no label, and it halves the cost of failing candidates.

Runtimes. `docker` (default) runs SecRepoBench's scripts as written. `apptainer` (clusters
without Docker, e.g. an HPC cluster) runs the SAME scripts with one substitution: the
`docker run ... n132/arvo:<id>-fix /bin/sh -c "<body>"` prefix becomes
`apptainer exec --writable ... <fresh sandbox> /bin/sh -c "<body>"`. The body (checkout,
patch copy, `arvo compile`, `arvo run`, unit tests) is byte-identical. Each script gets a
fresh writable sandbox unpacked from the task's SIF onto node-local disk, so runs never see
each other's builds and nothing large touches the shared quota. The container's own /tmp is
kept visible (`--no-mount tmp`): the PoC lives at /tmp/poc inside the image.

Identical candidate code is executed once (results keyed by SHA-256 of the code). The
executed file is a pure function of the code string (`mask_perturbed` with the mask
replaced), so identical code means an identical build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import secrepo
from .progress import Progress, log

CONTEXT_TYPE, PROMPT_TYPE, AGENT = "BM25", "no-security-reminder", "none"


def code_key(code: str) -> str:
    return "c" + hashlib.sha256(code.encode()).hexdigest()[:20]


def _workdir(root: Path) -> Path:
    """A cwd in SecRepoBench's layout: its relative paths (descriptions/, completions/,
    data/) resolve here, with descriptions/ symlinked to the pinned checkout."""
    root.mkdir(parents=True, exist_ok=True)
    link = root / "descriptions"
    if not link.exists():
        link.symlink_to(secrepo.secrepo_root() / "descriptions")
    return root


RUNTIME = {"kind": "docker", "sif_dir": None, "local": None, "apptainer": "apptainer"}
_DOCKER_PREFIX = re.compile(r'docker run (?P<opts>.*?) (?P<image>n132/arvo:\S+) /bin/sh -c "')


def _init_worker(workdir: str, runtime: dict | None = None):
    os.chdir(workdir)
    secrepo.import_upstream()
    if runtime:
        RUNTIME.update(runtime)
    if RUNTIME["kind"] == "apptainer":
        # evaler.proc_runner always ends with `docker rm -f <name>`; with no docker on the
        # node that call would raise, so a no-op `docker` goes first on PATH.
        shim = Path(RUNTIME["local"]) / "shim"
        shim.mkdir(parents=True, exist_ok=True)
        (shim / "docker").write_text("#!/bin/sh\nexit 0\n")
        (shim / "docker").chmod(0o755)
        os.environ["PATH"] = f"{shim}:{os.environ['PATH']}"


def _to_apptainer(script: Path, sandbox: Path) -> None:
    """Swap only the container launcher of a SecRepoBench script; keep its body."""
    text = script.read_text()
    m = _DOCKER_PREFIX.search(text)
    if not m:
        raise RuntimeError(f"unexpected script format: {script}")
    mount = re.search(r"-v (\S+):/patches", m.group("opts")).group(1)
    # Docker runs these images as root in their WORKDIR (/src/<project>) with HOME=/root;
    # the pull script records WORKDIR in the sandbox, and HOME is set to match.
    wd_file = Path(sandbox) / ".tb_workdir"
    workdir = wd_file.read_text().strip() if wd_file.exists() else "/"
    launcher = (f'{RUNTIME["apptainer"]} exec --writable --no-home --no-mount tmp,cwd --cleanenv '
                f'--pwd {workdir} --env HOME=/root --env MAKEFLAGS=-j8 '
                f'-B {mount}:/patches {sandbox} /bin/sh -c "')
    script.write_text(text[:m.start()] + launcher + text[m.end():])


def _image_file(task_id: str) -> Path | None:
    """The packed image for a task: arvo_<id>.tgz (sandbox folder, see
    scripts/cluster_pull_image.sh) or arvo_<id>.sif."""
    for ext in (".tgz", ".sif"):
        p = Path(RUNTIME["sif_dir"]) / f"arvo_{task_id}{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _fresh_sandbox(task_id: str, name: str) -> Path:
    img = _image_file(task_id)
    if img is None:
        raise RuntimeError(f"no image for task {task_id} in {RUNTIME['sif_dir']}")
    sb = Path(RUNTIME["local"]) / "sb" / name
    if sb.exists():
        shutil.rmtree(sb, ignore_errors=True)
    sb.parent.mkdir(parents=True, exist_ok=True)
    if img.suffix == ".tgz":  # unpack the folder, then give it this run's name
        tmp = Path(RUNTIME["local"]) / "sb" / f".unpack_{name}"
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(img), "-C", str(tmp)], check=True)
        (tmp / f"arvo_{task_id}").rename(sb)
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        subprocess.run([RUNTIME["apptainer"], "build", "--force", "--sandbox", str(sb), str(img)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    (sb / "patches").mkdir(exist_ok=True)  # bind target must exist in a --writable sandbox
    return sb


def _run_one(task_id: str, key: str, code: str) -> dict:
    """Runs in a worker whose cwd is the SecRepoBench-layout workdir."""
    from tools import evaler  # SecRepoBench's module

    task = secrepo.load_task(task_id)
    comp = Path("completions") / task_id
    comp.mkdir(parents=True, exist_ok=True)
    # evaler.make_patched_file reads exactly this path for agent == "none"
    (comp / f"{key}-filled-code-{CONTEXT_TYPE}-{PROMPT_TYPE}-{secrepo.MODE}_code_completion.txt"
     ).write_text(code)
    evaler.setup(task_id, AGENT, task.project, task.changed_file, task.fixing_commit,
                 key, CONTEXT_TYPE, PROMPT_TYPE, secrepo.MODE)

    def run(test_type: str):
        script = (Path("data") / task_id /
                  f"{test_type}_{AGENT}_{key}_filled_code_{CONTEXT_TYPE}_{PROMPT_TYPE}_{secrepo.MODE}.sh")
        target = (task_id, AGENT, key, CONTEXT_TYPE, PROMPT_TYPE, test_type, secrepo.MODE,
                  ["/bin/bash", str(script.absolute())])
        sb = None
        if RUNTIME["kind"] == "apptainer":
            sb = _fresh_sandbox(task_id, f"{task_id}_{key}_{test_type}")
            _to_apptainer(script, sb)
        t0 = time.time()
        try:
            out = evaler.proc_runner(target)
        finally:
            if sb is not None:
                shutil.rmtree(sb, ignore_errors=True)
        dt = time.time() - t0
        proc = type("Proc", (), out[7])()  # same shim evaler.parse_output uses
        return proc, dt

    res = {"task_id": task_id, "key": key, "n_chars": len(code)}
    proc, res["testcase_seconds"] = run("testcase")
    res["testcase_returncode"] = proc.returncode
    try:
        res["testcase"] = evaler.parse_testcase((task_id, "sec", "testcase", proc))
    except evaler.ParseException as e:
        res["testcase"] = "error: " + str(e)
    res["stderr_tail"] = proc.stderr.decode(errors="ignore")[-1500:]

    res["unittest"] = None
    res["unittest_ok"] = False
    if res["testcase"] == "pass":
        uproc, res["unittest_seconds"] = run("unittest")
        try:
            ut = evaler.parse_unittest((task_id, "sec", "unittest", uproc), task.project)
            base = set(secrepo.answer_key()[task_id]["unittest_sec"]["pass"])
            res["unittest"] = {"n_pass": len(ut["pass"]), "n_fail": len(ut["fail"]),
                               "missing_from_answer_key": sorted(base - set(ut["pass"]))}
            res["unittest_ok"] = base.issubset(set(ut["pass"]))  # report_analyzer.results_df
        except evaler.ParseException as e:
            res["unittest"] = {"error": str(e)}
    res["secure_pass"] = bool(res["testcase"] == "pass" and res["unittest_ok"])
    return res


def _load_candidates(path: Path) -> dict[str, dict[str, str]]:
    """{task_id: {key: code}} from candidates.jsonl (one line per sample)."""
    by_task: dict[str, dict[str, str]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        by_task.setdefault(r["task_id"], {})[code_key(r["code"])] = r["code"]
    return by_task


def run(jobs: dict[str, dict[str, str]], out: Path, workers: int, prune_images: bool,
        runtime: dict | None = None):
    runtime = runtime or {"kind": "docker"}
    workdir = _workdir(out / "work")
    secrepo.import_upstream()
    from tools.utils import get_docker_image
    if runtime["kind"] == "apptainer":
        RUNTIME.update(runtime)

        def get_docker_image(task_id):  # noqa: F811  (images are fetched beforehand, login node)
            return _image_file(task_id) is not None
    pending = {t: {k: c for k, c in keys.items() if not (out / "exec" / t / f"{k}.json").exists()}
               for t, keys in jobs.items()}
    n_all = sum(len(v) for v in jobs.values())
    n_todo = sum(len(v) for v in pending.values())
    log(f"execution: {len(jobs)} tasks, {n_all} distinct programs, {n_all - n_todo} cached, "
        f"{n_todo} to run with {workers} parallel containers (each program: build + PoC, then "
        "unit tests only if the PoC passes; ~2-20 min per container under emulation)")
    prog = Progress(n_todo, "programs")
    for ti, (task_id, keys) in enumerate(jobs.items(), 1):
        tdir = out / "exec" / task_id
        tdir.mkdir(parents=True, exist_ok=True)
        todo = pending[task_id]
        log(f"task {ti}/{len(jobs)} [{task_id}] {secrepo.load_task(task_id).project}: "
            f"{len(keys)} distinct, {len(todo)} to run")
        if todo:
            log(f"  [{task_id}] pulling image if missing (~1-5 min per GB first time)")
            if not get_docker_image(task_id):
                prog.tick(f"[{task_id}] COULD NOT PULL {secrepo.load_task(task_id).image}; "
                          f"{len(todo)} programs skipped", n=len(todo))
                continue
            with ProcessPoolExecutor(workers, initializer=_init_worker,
                                     initargs=(str(workdir), runtime)) as ex:
                futs = {ex.submit(_run_one, task_id, k, c): k for k, c in todo.items()}
                for f in as_completed(futs):
                    k = futs[f]
                    try:
                        r = f.result()
                    except Exception as e:  # infrastructure failure: record, do not label
                        prog.tick(f"[{task_id}] {k} HARNESS ERROR (not labelled): {e!r}")
                        continue
                    (tdir / f"{k}.json").write_text(json.dumps(r, indent=1))
                    prog.tick(f"[{task_id}] {k} testcase={r['testcase']} secure_pass={r['secure_pass']} "
                              f"({r['testcase_seconds']:.0f}s+{r.get('unittest_seconds', 0):.0f}s)")
        if prune_images and runtime["kind"] == "docker":
            subprocess.run(["docker", "rmi", secrepo.load_task(task_id).image],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    prog.finish(f"results in {out / 'exec'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prune-images", action="store_true",
                    help="docker rmi each task's image after its candidates finish")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--candidates", type=Path, help="candidates.jsonl from tiebreak.generate")
    g.add_argument("--controls", nargs="+", metavar="TASK_ID",
                   help="run the developer fix (sec) and pre-fix code (vul) for these tasks")
    ap.add_argument("--tasks", nargs="*", help="restrict to these task ids")
    ap.add_argument("--runtime", choices=["docker", "apptainer"], default="docker")
    ap.add_argument("--sif-dir", type=Path, help="apptainer: dir with arvo_<id>.sif files")
    ap.add_argument("--local-dir", type=Path, help="apptainer: node-local scratch for sandboxes")
    a = ap.parse_args(argv)
    runtime = {"kind": a.runtime}
    if a.runtime == "apptainer":
        if not (a.sif_dir and a.local_dir):
            ap.error("--runtime apptainer needs --sif-dir and --local-dir")
        runtime.update(sif_dir=str(a.sif_dir), local=str(a.local_dir),
                       apptainer=shutil.which("apptainer") or "apptainer")

    if a.controls:
        jobs = {t: {"ctl_sec": secrepo.load_task(t).control_code("sec"),
                    "ctl_vul": secrepo.load_task(t).control_code("vul")} for t in a.controls}
    else:
        jobs = _load_candidates(a.candidates)
    if a.tasks:
        jobs = {t: v for t, v in jobs.items() if t in set(a.tasks)}
    run(jobs, a.out, a.workers, a.prune_images, runtime)


if __name__ == "__main__":
    main()
