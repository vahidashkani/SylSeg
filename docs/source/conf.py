project = "SylSeg"
copyright = "2026, SylSeg Developers"
author = "Vahid Ashkanichenarlogh"
release = "0.2.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
    "nbsphinx",
]


templates_path = ["_templates"]
exclude_patterns = []
language = "en"

html_theme = "sphinx_rtd_theme"
html_logo = "_static/images/Logo_v2.png"
html_title = "SylSeg Documentation"
html_static_path = ["_static"]

html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": True,
    "sticky_navigation": True,
    "includehidden": True,
    "titles_only": False,
}

html_css_files = ["css/custom.css"]

autosummary_generate = True
autodoc_member_order = "bysource"
nbsphinx_execute = "never"
