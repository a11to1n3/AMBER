"""Tests for llms.txt, the cross-tool Agent Skill, and examples/hybrid_llm_policy.py."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LLMS_TXT = ROOT / "docs" / "llms.txt"
SKILL_MD = ROOT / "skills" / "ambr" / "SKILL.md"
RECIPES_MD = ROOT / "skills" / "ambr" / "references" / "recipes.md"
HYBRID_EXAMPLE = ROOT / "examples" / "hybrid_llm_policy.py"


def _python_fences(text: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"```python\n(.*?)```", text, re.S)]


def _load_hybrid():
    spec = importlib.util.spec_from_file_location("hybrid_llm_policy", HYBRID_EXAMPLE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llms_txt_content_and_apis():
    text = LLMS_TXT.read_text(encoding="utf-8")
    assert text.startswith("# AMBER ABM\n")
    assert "self.record(" not in text or "not the older `self.record(...)`" in text
    for name in (
        "add_agents_from_table",
        "sbi_batch_calibrate",
        "ambr.mesa.columns",
        "am.animate",
        "am.compare_modes",
        "llms-full.txt",
        "hybrid_llm.html",
        "data_pipelines.html",
    ):
        assert name in text, name


def test_skill_frontmatter_and_references():
    text = SKILL_MD.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert match is not None, "SKILL.md must start with YAML frontmatter"
    frontmatter = match.group(1)
    assert re.search(r"^name:\s*ambr\s*$", frontmatter, re.M)
    desc = re.search(r"^description:\s*(.+)$", frontmatter, re.M)
    assert desc is not None and len(desc.group(1).strip()) > 20
    assert "references/recipes.md" in text
    assert RECIPES_MD.is_file()


def test_skill_and_recipes_python_fences_parse():
    for path in (SKILL_MD, RECIPES_MD):
        fences = _python_fences(path.read_text(encoding="utf-8"))
        assert fences, f"Expected Python fences in {path}"
        for idx, code in enumerate(fences):
            ast.parse(code, filename=f"{path.name}:fence{idx}")


def test_skill_pure_amber_fences_execute():
    fences = _python_fences(SKILL_MD.read_text(encoding="utf-8"))
    executed = 0
    for idx, code in enumerate(fences):
        if "from ambr.mesa" in code or "import mesa" in code:
            continue
        ns: dict = {}
        exec(compile(code, f"SKILL.md:fence{idx}", "exec"), ns)
        executed += 1
    assert executed >= 3


def test_hybrid_llm_policy_demo_and_adapter():
    mod = _load_hybrid()
    results, log = mod.run_demo(n=1_000, steps=14, seed=7)
    assert len(log) == 2
    assert results.model.height == 14
    assert {"lockdown", "stimulus", "infected_pct", "unemployment_pct", "mean_savings"} <= set(
        results.model.columns
    )

    state = {
        "day": 7,
        "infected_pct": 10.0,
        "recovered_pct": 2.0,
        "unemployment_pct": 12.0,
        "mean_savings": 100.0,
        "current_lockdown": 0.1,
    }

    # Clean JSON
    p_clean = mod.make_llm_policy(lambda _p: '{"lockdown": 0.4, "stimulus": 20, "rationale": "ok"}')
    assert p_clean(state) == {"lockdown": 0.4, "stimulus": 20.0, "rationale": "ok"}

    # Markdown-fenced JSON with out-of-range values gets clamped
    p_clamp = mod.make_llm_policy(
        lambda _p: 'Sure!\n```json\n{"lockdown": 5.0, "stimulus": -10, "rationale": "clamped"}\n```'
    )
    out = p_clamp(state)
    assert out["lockdown"] == 1.0 and out["stimulus"] == 0.0 and out["rationale"] == "clamped"

    # Malformed JSON falls back deterministically
    p_bad = mod.make_llm_policy(lambda _p: "not valid json")
    fb_bad = p_bad(state)
    expected = mod.rule_policy(state)
    assert fb_bad["lockdown"] == expected["lockdown"]
    assert fb_bad["stimulus"] == expected["stimulus"]
    assert fb_bad["rationale"].startswith("fallback (")

    # Exception falls back deterministically
    def _boom(_p: str) -> str:
        raise RuntimeError("API timeout")

    p_err = mod.make_llm_policy(_boom)
    fb_err = p_err(state)
    assert fb_err["lockdown"] == expected["lockdown"]
    assert fb_err["rationale"].startswith("fallback (")


def test_skill_dir_is_excluded_from_sdist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "prune skills" in manifest


@pytest.mark.parametrize("name", ["llms.txt", "hybrid_llm.rst"])
def test_docs_files_present(name: str):
    assert (ROOT / "docs" / name).is_file()


def test_readme_introduces_agent_skill_and_llms_txt():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in (
        "npx skills add a11to1n3/AMBER",
        "skills/ambr/SKILL.md",
        "https://ambr.readthedocs.io/en/latest/llms.txt",
        "https://ambr.readthedocs.io/en/latest/llms-full.txt",
        "#using-amber-with-ai-coding-assistants",
    ):
        assert needle in readme, needle


def test_context7_json_valid_and_excluded_from_sdist():
    import json

    cfg_path = ROOT / "context7.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "docs" in cfg["folders"]
    assert "skills/ambr" in cfg["folders"]
    assert cfg["rules"]
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "exclude context7.json" in manifest
