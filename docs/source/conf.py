project = "SylSeg"
copyright = "2026, SylSeg Developers"
author = "Vahid Ashkanichenarlogh"
release = "0.1.0"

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
html_title = "SylSeg Documentation"
html_static_path = ["_static"]

html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": False,
    "sticky_navigation": True,
    "includehidden": True,
    "titles_only": False,
    "style_nav_header_background": "#2980B9",
}

html_css_files = ["css/custom.css"]

autosummary_generate = True
autodoc_member_order = "bysource"
nbsphinx_execute = "never"
