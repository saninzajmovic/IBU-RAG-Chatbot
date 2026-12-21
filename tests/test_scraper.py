from ibu_rag.scraper import html_to_markdown, parse_sitemap

SITEMAP = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://www.ibu.edu.ba/</loc></url>
  <url><loc> https://www.ibu.edu.ba/about </loc></url>
  <url><loc>https://www.ibu.edu.ba/</loc></url>
</urlset>"""


def test_parse_sitemap_deduplicates_and_keeps_order():
    assert parse_sitemap(SITEMAP) == ["https://www.ibu.edu.ba/", "https://www.ibu.edu.ba/about"]


def test_html_to_markdown_strips_boilerplate():
    html = """<html><body>
      <header>Site header</header><nav>Menu</nav>
      <main><h1>Tuition</h1><p>Fees are <b>7,000 KM</b>.</p><img src="x.png"></main>
      <footer>Footer</footer><script>alert(1)</script>
    </body></html>"""
    md = html_to_markdown(html)
    assert "# Tuition" in md
    assert "**7,000 KM**" in md
    for noise in ("Site header", "Menu", "Footer", "alert", "x.png"):
        assert noise not in md
