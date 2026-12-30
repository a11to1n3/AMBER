"""Package metadata and release-surface checks."""

from importlib import util
from importlib.metadata import version
from pathlib import Path

import ambr


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_version_matches_distribution_metadata():
    assert ambr.__version__ == version("ambr")


def test_documentation_version_matches_distribution_metadata():
    spec = util.spec_from_file_location("ambr_docs_conf", ROOT / "docs" / "conf.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.release == version("ambr")
    assert module.version == version("ambr")


def test_python_support_floor_is_declared_consistently():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'requires-python = ">=3.10"' in pyproject
    assert '"Programming Language :: Python :: 3.10"' in pyproject
    assert '"Programming Language :: Python :: 3.9"' not in pyproject


def test_bayesian_optimization_docs_do_not_claim_gaussian_process():
    from ambr.optimization import bayesian_optimization

    doc = bayesian_optimization.__doc__ or ""
    assert "RandomForest" in doc
    assert "Gaussian Process facade" not in doc
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "SMAC Gaussian-process" not in readme
    assert "RandomForest" in readme
    assert "ambr[gpu]" in readme
    assert "ambr[viz]" in readme


def test_contact_email_is_not_a_placeholder():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert "example.com" not in ambr.__email__
    assert "@uni-osnabrueck.de" in ambr.__email__
    assert "example.com" not in pyproject
    assert ambr.__email__ in pyproject
    assert ambr.__email__ in citation
    assert "example.com" not in citation


def test_citation_release_date_matches_changelog():
    """The citation and changelogs agree on the public release version and date."""
    import re
    from packaging.version import Version

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    rst = (ROOT / "docs" / "changelog.rst").read_text(encoding="utf-8")

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    proj_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    cite_date = re.search(r'^date-released:\s*"(\d{4}-\d{2}-\d{2})"', citation, re.M)
    cite_ver = re.search(r'^version:\s*"([^"]+)"', citation, re.M)
    md_ver = re.search(r"^## v(\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})", changelog, re.M)
    rst_ver = re.search(r"^\[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})", rst, re.M)

    assert proj_ver and cite_date and cite_ver and md_ver and rst_ver
    public_version = Version(proj_ver.group(1)).public
    assert cite_ver.group(1) == md_ver.group(1) == rst_ver.group(1) == public_version
    assert cite_date.group(1) == md_ver.group(2) == rst_ver.group(2)


def test_local_only_paths_are_excluded_from_release_surface():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "paper/" in gitignore
    assert "paper.zip" in gitignore
    assert ".claude/" in gitignore
    assert "prune .claude" in manifest
    assert "prune .github" in manifest
    assert "prune benchmarks" in manifest
    assert "prune docs" in manifest
    assert "prune examples" in manifest
    assert "prune paper" in manifest
    assert "prune tests" in manifest
    assert "exclude paper.zip" in manifest


def test_conda_forge_recipe_matches_project_dependencies():
    """The conda-forge recipe requires what ``project.dependencies`` requires."""
    import re

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    recipe = (ROOT / "packaging" / "conda-forge" / "recipe.yaml").read_text(encoding="utf-8")

    block = re.search(r"^dependencies = \[(.*?)^\]", pyproject, re.M | re.S)
    assert block
    declared = {
        re.sub(r"\s+", " ", re.sub(r"(>=|==|<)", r" \1", item)).strip()
        for item in re.findall(r'^\s*"([^"]+)"', block.group(1), re.M)
    }
    run = re.search(r"^  run:\n((?:    - .*\n)+)", recipe, re.M)
    assert run
    required = {line.strip()[2:] for line in run.group(1).splitlines()}
    assert required - {"python >=${{ python_min }}"} == declared
    assert "noarch: python" in recipe
    assert "license: BSD-3-Clause" in recipe


def test_project_is_named_amber_abm_in_package_metadata():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    recipe = (ROOT / "packaging" / "conda-forge" / "recipe.yaml").read_text(encoding="utf-8")

    assert 'description = "AMBER ABM: ' in pyproject
    assert 'title: "AMBER ABM: ' in citation
    assert 'summary: "AMBER ABM: ' in recipe
    assert 'name = "ambr"' in pyproject


def test_paper_citation_matches_arxiv_metadata():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docs_home = (ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")

    for text in (readme, docs_home):
        assert "@misc{pham2026ambercolumnarframeworkagentbased," in text
        assert "title={AMBER: A Columnar Framework for Agent-Based Modelling at Scale}," in text
        assert "author={Anh-Duy Pham and Phuc Linh Ngo}," in text
        assert "year={2026}," in text
        assert "eprint={2601.16292}," in text
        assert "archivePrefix={arXiv}," in text
        assert "primaryClass={cs.MA}," in text
        assert "url={https://arxiv.org/abs/2601.16292}," in text
        assert "pham2026amber," not in text
        assert "Columnar Architecture" not in text

    assert "preferred-citation:" in citation
    assert 'title: "AMBER: A Columnar Framework for Agent-Based Modelling at Scale"' in citation
    assert "family-names: Pham" in citation
    assert "family-names: Ngo" in citation
    assert 'value: "arXiv:2601.16292"' in citation
    assert 'url: "https://arxiv.org/abs/2601.16292"' in citation
