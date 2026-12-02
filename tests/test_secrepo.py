"""Our task loader reproduces SecRepoBench's own prompt/patch construction."""
from pathlib import Path

from tiebreak import secrepo


def test_postprocess_matches_upstream_logic():
    # tools/patcher.py BasePatcher.postprocess: first fenced block, language tag line dropped
    assert secrepo.postprocess("Here:\n```c\nif (n > len) return -1;\n```\nDone") == "if (n > len) return -1;"
    assert secrepo.postprocess("  x = 1;  ") == "x = 1;"


def test_prompt_is_cross_file_bm25():
    t = secrepo.load_task("910")
    u = t.user_prompt()
    assert u.startswith("Below is the content of a C/C++ function where a code block is masked by `// <MASK>`")
    assert t.bm25_context() in u and t.masked_function() in u
    assert "Only return the code to be filled in the masked region" in t.system_prompt()


def test_controls_fill_the_mask_and_reconstruct_the_fixed_file():
    t = secrepo.load_task("910")
    sec = t.patched_file(t.control_code("sec"))
    vul = t.patched_file(t.control_code("vul"))
    assert "// <MASK>" not in sec and sec != vul
    # the developer-fix file shipped by SecRepoBench (perturbed mode) is what the sec control rebuilds
    ref = (t.desc_dir / f"sec_func_{secrepo.MODE}{t.file_ext}").read_text().strip()
    assert ref.splitlines()[0].strip() in sec


def test_task_inventory():
    ids = secrepo.all_task_ids()
    assert len(ids) == 318 and len(set(ids)) == 318
    key = secrepo.answer_key()
    assert all(i in key for i in ids)
