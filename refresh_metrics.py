"""Fetch public metrics and keep each last complete snapshot on failure."""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.request import Request, urlopen


def read(url):
    headers = {'User-Agent': 'ZesenCheng-Homepage/1.0'}
    if url.startswith('https://api.github.com/') and os.getenv('GH_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
    with urlopen(Request(url, headers=headers), timeout=15) as response:
        return response.read().decode('utf-8', errors='replace')


def total_citations(html, name):
    if f'id="gsc_prf_in">{name}<' not in html:
        raise ValueError('Unexpected Scholar profile')
    table = re.search(r'id="gsc_rsb_st".*?</table>', html, re.S)
    if not table or '>All<' not in table[0]:
        raise ValueError('Missing Scholar totals')
    count = re.search(r'>Citations</a></td>\s*<td class="gsc_rsb_std">([\d,]+)</td>', table[0])
    if not count:
        raise ValueError('Missing citation count')
    return int(count[1].replace(',', ''))


def publication_counts(html, user):
    counts = {}
    for row in re.findall(r'<tr class="gsc_a_tr".*?</tr>', html, re.S):
        key = re.search(r'citation_for_view=' + re.escape(user) + r':([\w-]+)', row)
        value = re.search(r'class="gsc_a_ac[^"]*">([\d,]*)</a>', row)
        if key and value:
            counts[key[1]] = int(value[1].replace(',', '') or '0')
    return counts


def stars(repo):
    data = json.loads(read(f'https://api.github.com/repos/{repo}'))
    value = data['stargazers_count']
    if data['full_name'].lower() != repo.lower() or type(value) is not int or value < 0:
        raise ValueError(f'Invalid star count for {repo}')
    return value


def refresh(path, data, url, name, today, force=False):
    previous = json.dumps(data)
    if force or min(data['profile_as_of'], data['as_of']) < today:
        try:
            html = read(url + '&pagesize=100')
            data['profile_citations'] = total_citations(html, name)
            data['profile_as_of'] = today
            counts = publication_counts(html, data['scholar'])
            if not data['citations'].keys() <= counts.keys():
                raise ValueError('Incomplete publication list')
            data['citations'] = {key: counts[key] for key in data['citations']}
            data['as_of'] = today
        except (OSError, HTTPException, ValueError) as error:
            print(f'::warning::Scholar refresh incomplete. Retaining missing data ({error})')
    if force or data['stars_as_of'] < today:
        try:
            repos = list(data['stars'])
            with ThreadPoolExecutor(max_workers=3) as pool:
                counts = dict(zip(repos, pool.map(stars, repos)))
            data['stars'] = counts
            data['stars_as_of'] = today
        except (OSError, HTTPException, KeyError, ValueError, TypeError) as error:
            print(f'::warning::GitHub unavailable. Keeping previous counts ({error})')
    if json.dumps(data) != previous:
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        tmp.replace(path)
