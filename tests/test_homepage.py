import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

import build
import refresh_metrics


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files, self.ids, self.targets = set(), set(), set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == 'id':
                self.ids.add(value)
            if key == 'data-shot':
                self.files.add(f'media/projects/qwen/step{value}.mp4')
            if key in ('href', 'src', 'poster') and value:
                ref = urlsplit(value)
                if not ref.scheme and not ref.netloc:
                    if ref.path:
                        self.files.add(ref.path)
                    elif ref.fragment:
                        self.targets.add(ref.fragment)


class Website(unittest.TestCase):
    def test_generated_pages_and_local_assets(self):
        for lang, filename in [('zh', 'index.html'), ('en', 'en.html')]:
            with self.subTest(lang=lang):
                text = Path(filename).read_text(encoding='utf-8')
                self.assertEqual(text, build.page_html(lang))
                page = Links()
                page.feed(text)
                self.assertFalse(page.targets - page.ids, page.targets - page.ids)
                self.assertTrue({'neso', 'videollama3', 'research', 'publications', 'cv'} <= page.ids)
                page.files.add('media/projects/qwen/bike.jpg')
                for css in ('style.css', 'assets/css/academicons.css'):
                    for src in re.findall(r'url\(([^)]+)\)', Path(css).read_text()):
                        page.files.add(str(Path(css).parent / urlsplit(src.strip("'\"")).path))
                for name in page.files:
                    path = Path(name)
                    self.assertTrue(path.resolve().is_relative_to(Path.cwd()) and path.is_file(), name)
                self.assertEqual(text.count('id="film"'), 1)
                self.assertNotIn('neso-dialogue', text)
                footer = text.split('<footer class="site-footer">', 1)[1]
                self.assertIn('class="traffic" hidden', footer)
                self.assertEqual(footer.count('data-visitors'), 1)
                self.assertEqual(footer.count('data-views'), 1)
                self.assertIn('访客' if lang == 'zh' else 'Visitors', footer)
                self.assertIn('浏览' if lang == 'zh' else 'Views', footer)

    def test_intro_totals(self):
        self.assertEqual(set(build.STAR_REPOS), {'DAMO-NLP-SG/VideoLLaMA2', 'DAMO-NLP-SG/VideoLLaMA3',
                                                'alibaba-damo-academy/RynnBrain', 'molinx-ai/Neso'})
        counts = re.findall(r'<b>([\d,]+)</b>', build.intro_metrics())
        self.assertEqual(counts, [f"{build.IMPACT['profile_citations']:,}",
                                  f"{sum(build.IMPACT['stars'][r] for r in build.STAR_REPOS):,}"])

    def test_metric_refresh_and_fallback(self):
        data = dict(scholar='test', profile_citations=30, citations={'key': 4},
                    stars={'a/b': 2, 'a/c': 3}, as_of='2026-01-01',
                    stars_as_of='2026-01-01', profile_as_of='2026-01-01')
        html = ('<div id="gsc_prf_in">Test</div><table id="gsc_rsb_st"><th>All</th>'
                '<td><a>Citations</a></td><td class="gsc_rsb_std">2,031</td></table>'
                '<tr class="gsc_a_tr"><a href="?citation_for_view=test:key"></a>'
                '<a class="gsc_a_ac gs_ibl">19</a></tr>')

        def read(url):
            if url.startswith('https://scholar.google.com'):
                return html
            return json.dumps(dict(full_name=url.split('/repos/')[1], stargazers_count=42))

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'impact.json'
            args = (path, data, 'https://scholar.google.com/citations?user=test', 'Test')
            with patch.object(refresh_metrics, 'read', side_effect=read):
                refresh_metrics.refresh(*args, '2026-01-02')
            self.assertEqual(data['profile_citations'], 2031)
            self.assertEqual(data['citations'], {'key': 19})
            self.assertEqual(sum(data['stars'].values()), 84)
            saved = json.loads(path.read_text())
            with patch.object(refresh_metrics, 'read', side_effect=OSError('offline')), patch('builtins.print'):
                refresh_metrics.refresh(*args, '2026-01-03')
            self.assertEqual(data, saved)
