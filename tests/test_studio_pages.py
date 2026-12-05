"""GRAFT Studio pages: the shell links only files the server serves, the Cell Studio page embeds."""

import re

from graft import cell_studio as CS


def test_shell_links_served_static_files():
    html = (CS.WEB / "shell.html").read_text(encoding="utf-8")
    for name in re.findall(r'/static/([\w.]+)"', html):
        assert name in CS.STATIC, name
        assert (CS.WEB / name).is_file(), name


def test_cell_page_gets_embed_css_and_focus():
    page = CS.cell_page().decode("utf-8")
    assert "<style id='embed'>" in page and "dataset.focus" in page
    assert page.index("<style id='embed'>") < page.index("</head>")


def test_shell_drives_the_cell_same_origin():
    js = (CS.WEB / "shell.js").read_text(encoding="utf-8")
    assert "/g1/" not in js and "`/cell/?theme=" in js
