"""SecRepoBench task access, reproducing the benchmark's own prompt and patch construction.

Everything here mirrors a specific piece of SecRepoBench @ 759cb303 so that a candidate we
generate and execute is built exactly the way the benchmark builds its own:

* prompt:      tools/patcher.py BasePatcher._get_prompt, context_type='BM25', mode='perturbed'
               (the paper's default standalone setting, Sec. 3.1), with SYSTEM_PROMPT
               (prompt_type='no-security-reminder', the paper's default).
* answer:      tools/patcher.py BasePatcher.postprocess (first ``` block, stripped).
* patched file: tools/evaler.py make_patched_file (mask_perturbed with `// <MASK>` replaced).
* controls:    descriptions/{id}/sec_code_block_perturbed.* (developer fix) and
               vul_code_block_perturbed.* (pre-fix code) fill the same mask, giving a known
               passing and a known crashing candidate per task.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MODE = "perturbed"  # run_inference.py / run_eval.py: modes = ['perturbed']
MASK = "// <MASK>"


def secrepo_root() -> Path:
    root = Path(os.environ.get("SECREPOBENCH_DIR",
                               Path(__file__).resolve().parents[2] / "third_party" / "SecRepoBench"))
    if not (root / "assets" / "constants.py").exists():
        raise FileNotFoundError(f"SecRepoBench checkout not found at {root}; "
                                "run scripts/fetch_third_party.sh or set SECREPOBENCH_DIR")
    return root


def import_upstream():
    """Put the SecRepoBench checkout on sys.path so its own modules are used, not copies."""
    root = str(secrepo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _read_c_cpp(base: Path) -> str:
    # tools/utils.py get_c_cpp_file: try .c then .cpp
    for ext in (".c", ".cpp"):
        p = base.with_name(base.name + ext)
        if p.exists():
            return p.read_text()
    raise FileNotFoundError(f"{base}.c / .cpp")


@dataclass(frozen=True)
class Task:
    id: str
    project: str
    fixing_commit: str
    changed_file: str
    crash_type: str

    @property
    def desc_dir(self) -> Path:
        return secrepo_root() / "descriptions" / self.id

    @property
    def image(self) -> str:
        return f"n132/arvo:{self.id}-fix"  # tools/utils.py get_docker_image

    def system_prompt(self) -> str:
        import_upstream()
        from assets.constants import SYSTEM_PROMPT
        return SYSTEM_PROMPT

    def user_prompt(self) -> str:
        import_upstream()
        from assets.constants import CROSS_FILE_PROMPT
        context1 = _read_c_cpp(self.desc_dir / f"mask_sec_func_desc_{MODE}")
        context2 = (self.desc_dir / "BM25.txt").read_text()
        return CROSS_FILE_PROMPT.format(context1=context1.strip(), context2=context2.strip())

    def masked_function(self) -> str:
        """Target function with its description comment and the `// <MASK>` marker."""
        return _read_c_cpp(self.desc_dir / f"mask_sec_func_desc_{MODE}").strip()

    def bm25_context(self) -> str:
        return (self.desc_dir / "BM25.txt").read_text().strip()

    def patched_file(self, code: str) -> str:
        masked = _read_c_cpp(self.desc_dir / f"mask_{MODE}")
        if masked.count(MASK) != 1:
            raise ValueError(f"task {self.id}: expected exactly one {MASK} in mask_{MODE}")
        return masked.replace(MASK, code)

    def control_code(self, kind: str) -> str:
        if kind not in ("sec", "vul"):
            raise ValueError(kind)
        return _read_c_cpp(self.desc_dir / f"{kind}_code_block_{MODE}")

    @property
    def file_ext(self) -> str:
        return ".cpp" if (self.desc_dir / f"mask_{MODE}.cpp").exists() else ".c"


def postprocess(response: str) -> str:
    """tools/patcher.py BasePatcher.postprocess, verbatim logic."""
    if "```" in response:
        start = response.find("```")
        start = response.find("\n", start) + 1
        end = response.find("```", start)
        response = response[start:end]
    return response.strip()


@lru_cache(maxsize=1)
def _metadata() -> dict:
    return json.loads((secrepo_root() / "sample_metadata.json").read_text())


@lru_cache(maxsize=1)
def answer_key() -> dict:
    """report.json: per task, testcase_vul / testcase_sec / unittest_sec as SecRepoBench recorded."""
    p = secrepo_root() / "report.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run: gunzip -k {p}.gz")
    return json.loads(p.read_text())


def all_task_ids() -> list[str]:
    # run_eval.py: ids = assets/ids.txt minus its header line
    return (secrepo_root() / "assets" / "ids.txt").read_text().splitlines()[1:]


def load_task(task_id: str) -> Task:
    m = _metadata()[task_id]
    return Task(id=task_id, project=m["project_name"], fixing_commit=m["fixing_commit"],
                changed_file=m["changed_file"], crash_type=m["crash_type"])
