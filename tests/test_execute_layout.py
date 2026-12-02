"""SecRepoBench's own setup() builds the scripts from our layout, with our candidate inside."""
import os

from tiebreak import execute, secrepo


def test_upstream_setup_writes_expected_scripts(tmp_path, monkeypatch):
    work = execute._workdir(tmp_path / "work")
    monkeypatch.chdir(work)
    secrepo.import_upstream()
    from tools import evaler
    t = secrepo.load_task("910")
    code = "/* candidate */\n" + t.control_code("sec")
    key = execute.code_key(code)
    comp = work / "completions" / t.id
    comp.mkdir(parents=True)
    (comp / f"{key}-filled-code-BM25-no-security-reminder-perturbed_code_completion.txt").write_text(code)
    evaler.setup(t.id, "none", t.project, t.changed_file, t.fixing_commit, key,
                 "BM25", "no-security-reminder", "perturbed")
    d = work / "data" / t.id
    patched = (d / "patches" / f"patch_none_{key}_filled_code_BM25_no-security-reminder_perturbed.txt").read_text()
    assert patched == t.patched_file(code)            # the file that gets compiled
    tc = (d / f"testcase_none_{key}_filled_code_BM25_no-security-reminder_perturbed.sh").read_text()
    assert "n132/arvo:910-fix" in tc and t.fixing_commit in tc and "arvo compile" in tc and "arvo run" in tc
    assert f"$GIT_DIR/{t.changed_file}" in tc
    ut = (d / f"unittest_none_{key}_filled_code_BM25_no-security-reminder_perturbed.sh").read_text()
    assert "make check" in ut                         # assets/projects.py unittest_commands['lcms']


def test_code_key_is_content_hash():
    assert execute.code_key("a") == execute.code_key("a") != execute.code_key("a ")


def test_apptainer_rewrite_keeps_the_script_body(tmp_path, monkeypatch):
    work = execute._workdir(tmp_path / "work")
    monkeypatch.chdir(work)
    secrepo.import_upstream()
    from tools import evaler
    t = secrepo.load_task("910")
    code = t.control_code("vul")
    key = execute.code_key(code)
    comp = work / "completions" / t.id
    comp.mkdir(parents=True)
    (comp / f"{key}-filled-code-BM25-no-security-reminder-perturbed_code_completion.txt").write_text(code)
    evaler.setup(t.id, "none", t.project, t.changed_file, t.fixing_commit, key,
                 "BM25", "no-security-reminder", "perturbed")
    (tmp_path / "sb").mkdir()
    (tmp_path / "sb" / ".tb_workdir").write_text("/src/lcms\n")
    for kind in ("testcase", "unittest"):
        script = work / "data" / t.id / f"{kind}_none_{key}_filled_code_BM25_no-security-reminder_perturbed.sh"
        before = script.read_text()
        execute._to_apptainer(script, tmp_path / "sb")
        after = script.read_text()
        body_before = before.split('/bin/sh -c "', 1)[1]
        body_after = after.split('/bin/sh -c "', 1)[1]
        assert body_before == body_after                         # identical commands inside
        assert "docker run" not in after and "n132/arvo" not in after
        assert "apptainer exec --writable" in after and "--no-mount tmp" in after
        assert "--pwd /src/lcms" in after and "--env HOME=/root" in after
        assert f"{work}/data/{t.id}/patches:/patches" in after   # same mount source


def test_fresh_sandbox_from_tgz(tmp_path, monkeypatch):
    import subprocess
    src = tmp_path / "pack" / "arvo_910"
    (src / "src" / "lcms").mkdir(parents=True)
    (src / "tmp").mkdir()
    (src / "tmp" / "poc").write_bytes(b"\x00crash")
    sifdir = tmp_path / "sif"
    sifdir.mkdir()
    subprocess.run(["tar", "-C", str(tmp_path / "pack"), "-czf", str(sifdir / "arvo_910.tgz"), "arvo_910"], check=True)
    monkeypatch.setitem(execute.RUNTIME, "sif_dir", str(sifdir))
    monkeypatch.setitem(execute.RUNTIME, "local", str(tmp_path / "local"))
    a = execute._fresh_sandbox("910", "910_k_testcase")
    b = execute._fresh_sandbox("910", "910_k_unittest")
    assert a != b and (a / "tmp" / "poc").read_bytes() == b"\x00crash"   # PoC kept in the image's /tmp
    assert (a / "patches").is_dir() and (a / "src" / "lcms").is_dir()
    assert execute._image_file("999") is None
