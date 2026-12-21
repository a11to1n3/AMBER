# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document) are in another directory, add these
# directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import sys
from importlib.metadata import PackageNotFoundError, version as metadata_version

# Headless backend for any docs that exercise ambr.viz / matplotlib.
# The library itself never calls matplotlib.use().
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, os.path.abspath('../src'))

# -- Project information -----------------------------------------------------

project = 'AMBER ABM'
copyright = '2024-2026, a11to1n3'
author = 'a11to1n3'

# The full version, including alpha/beta/rc tags
try:
    release = metadata_version('ambr')
except PackageNotFoundError:
    release = '0.13.0'
version = release

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'myst_parser',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# The suffix(es) of source filenames.
source_suffix = {
    '.rst': None,
    '.md': 'myst_parser',
}

# The master toctree document.
master_doc = 'index'

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = 'sphinx_rtd_theme'

# Page titles read "<page> — AMBER ABM documentation", without the version.
html_title = 'AMBER ABM documentation'

# One canonical URL per page, so search engines index a single copy instead
# of one per version. Read the Docs sets the variable; other builds have none.
html_baseurl = os.environ.get('READTHEDOCS_CANONICAL_URL', '')

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# The picture grid of the examples page, and the colours around the logo.
html_css_files = ['gallery.css', 'logo.css']

# The logo at the top of the sidebar, in place of the project's name, and the
# icon in the browser tab.
html_logo = '_static/logo/amber-logo-dark.svg'
html_favicon = '_static/logo/favicon.ico'
html_theme_options = {
    'logo_only': True,
    'style_nav_header_background': '#2b1708',
}


def _record_viewer_example(app, exception):
    """Save browser player recordings next to the built HTML pages."""
    if exception is not None or app.builder.format != "html":
        return
    import runpy

    out = os.path.join(app.outdir, "viewer")
    os.makedirs(out, exist_ok=True)
    docs_dir = os.path.dirname(os.path.abspath(__file__))
    for script_name, html_name in (
        ("viewer_example.py", "forest_fire.html"),
        ("viewer_schelling.py", "schelling.html"),
        ("viewer_spatial_seir.py", "spatial_seir.html"),
    ):
        example = runpy.run_path(os.path.join(docs_dir, script_name))
        recording = example["recording"]
        recording.document["theme"] = "light"  # match the docs theme
        recording.save(os.path.join(out, html_name))


def _link_public_name(app, env, node, contnode):
    """Links a public name such as ``ambr.Model`` to its entry, ``ambr.model.Model``."""
    package, _, name = node.get("reftarget", "").partition(".")
    if node.get("refdomain") != "py" or package != "ambr" or not name:
        return None
    import ambr

    public, dot, member = name.partition(".")
    found = getattr(ambr, public, None)
    module = getattr(found, "__module__", None)
    if module is None:
        return None
    target = f"{module}.{found.__qualname__}{dot}{member}"
    return env.get_domain("py").resolve_xref(
        env, node["refdoc"], app.builder, node["reftype"], target, node, contnode)


def _write_llms_files(app, exception):
    """Emit ``llms.txt`` and concatenated ``llms-full.txt`` for Read the Docs / LLMs."""
    if exception is not None or app.builder.format != "html":
        return
    docs_dir = os.path.dirname(os.path.abspath(__file__))
    llms_src = os.path.join(docs_dir, "llms.txt")
    if not os.path.isfile(llms_src):
        return
    with open(llms_src, encoding="utf-8") as fh:
        llms_text = fh.read().rstrip() + "\n"
    with open(os.path.join(app.outdir, "llms.txt"), "w", encoding="utf-8") as fh:
        fh.write(llms_text)

    parts = [llms_text]
    for name in (
        "quickstart.rst",
        "going_faster.rst",
        "data_pipelines.rst",
        "sbi_calibration.rst",
        "hybrid_llm.rst",
        "from_mesa.rst",
        "mesa_adapter.rst",
        "viewer.rst",
        "reproducibility.rst",
    ):
        guide_path = os.path.join(docs_dir, name)
        if os.path.isfile(guide_path):
            with open(guide_path, encoding="utf-8") as fh:
                content = fh.read().rstrip()
            parts.append(f"\n---\n<!-- source: docs/{name} -->\n\n{content}\n")
    with open(os.path.join(app.outdir, "llms-full.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(parts))


def setup(app):
    app.connect("build-finished", _record_viewer_example)
    app.connect("build-finished", _write_llms_files)
    app.connect("missing-reference", _link_public_name)

# -- Extension configuration -------------------------------------------------

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

# Autodoc settings
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}

# Autosummary settings
autosummary_generate = True

# Intersphinx mapping
intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'polars': ('https://docs.pola.rs/py-polars/html/', None),
    'networkx': ('https://networkx.org/documentation/stable/', None),
}
