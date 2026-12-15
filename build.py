"""Build the two static homepages with the Python standard library."""

from __future__ import annotations

import json
import re
from html import escape, unescape
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTENT = HERE / "content"
NAME = "Zesen Cheng"

EXTRA = {
    "zh": {
        "nav": [("关于", "#about"), ("研究", "#research"), ("项目", "#projects"), ("论文", "#publications"), ("经历", "#cv")],
        "switch": "English",
        "affiliation": "北京大学 · 计算机博士研究生",
        "bio": "我致力于提升多模态基础模型的视频理解（{video}）、具身理解（{brain}）、编程与 Agent 能力（{coding}）。我的目标是在海量仿真环境中通过强化学习融合这些能力（{agent}），让同一个模型适配任意构型的机器人，在任意场景中完成任意任务。",
        "research": "研究路线", "projects": "研究项目", "publications": "精选论文",
        "research_note": "从多模态理解到机器人自主决策，再到多场景并行仿真。点击代表项目查看研究成果。",
        "background": "教育与实习经历",
        "footer": f"{NAME} · 北京大学",
        "back": "返回顶部",
    },
    "en": {
        "nav": [("about", "#about"), ("research", "#research"), ("projects", "#projects"), ("publications", "#publications"), ("CV", "#cv")],
        "switch": "中文",
        "affiliation": "PhD student in Computer Science · Peking University",
        "bio": "I work on video understanding ({video}), embodied understanding ({brain}), and coding and agent capabilities ({coding}) in multimodal foundation models. My goal is to bring these capabilities together through reinforcement learning in large-scale simulation ({agent}), so a single model can control any robot and perform any task in any environment.",
        "research": "Research trajectory", "projects": "Selected projects", "publications": "Selected publications",
        "research_note": "From video understanding to robot action. Select a project to explore its demos.",
        "background": "Education & internships",
        "footer": f"{NAME} · Peking University",
        "back": "back to top",
    },
}


def trajectory(zh):
    stages = [
        ("多模态基础模型", "Multimodal Foundation Models",
         "融合画面、语音与文本，构建多模态基础模型的通用理解能力，并探索其 Visual Coding 能力。", "Integrate visual, spoken and textual inputs to develop general-purpose understanding in multimodal foundation models and explore their visual coding capabilities.",
         [(name, "#" + key) for key, name, *_ in QWEN_MODELS] +
         [("VideoLLaMA 2", "#videollama2"), ("VideoLLaMA 3", "#videollama3")]),
        ("具身大脑", "Embodied Brain",
         "基于通用视觉理解能力，构建具身场景下的空间感知、状态识别与可供性（Affordance）推理能力。", "Build on general visual understanding to develop spatial perception, state recognition and affordance reasoning in embodied settings.",
         [("RynnBrain 1.1", "#rynn")]),
        ("Robot Use Agent", "Robot Use Agent",
         "通过在仿真场景中强化学习，融合多模态基础模型的具身理解与 Coding Agent 能力，实现自主决策与具身操作。", "Use reinforcement learning in simulation to combine multimodal foundation models’ embodied understanding and coding agent capabilities for autonomous decision-making and robotic manipulation.",
         [("Neso", "#neso")]),
        ("Embodied Environment Scaling", "Embodied Environment Scaling",
         "规模化构建多样化的仿真环境，通过大规模强化学习，探索具身 Agent 的能力扩展与泛化规律。", "Build diverse simulation environments at scale and use large-scale reinforcement learning to study how embodied agents’ capabilities and generalization scale.",
         [])
    ]
    verbs = ('Perceive', 'Understand', 'Act', 'Scale')
    items = []
    for i, (cn, en, desc, english, works) in enumerate(stages):
        title = cn if zh else en
        label = ('代表项目' if zh else 'Selected work') if works else ('未来探索' if zh else 'Future direction')
        groups = [works[:len(QWEN_MODELS)], works[len(QWEN_MODELS):]] if i == 0 else [works]
        links = ''.join('<span class="work-group">' + ''.join(
            f'<a href="{href}">{name}</a>' for name, href in group
        ) + '</span>' for group in groups if group)
        items.append(f'''<li class="step"><div class="stage-content" tabindex="0"><div class="sketch" aria-hidden="true"><canvas></canvas><span></span></div>
          <span class="step-id">0{i+1} · {verbs[i]}</span><h3>{title}</h3>
          <p>{desc if zh else english}</p><div class="work"><span class="work-label">{label}</span>{links}</div></div></li>''')
    return f'''<div class="track"><canvas class="route-path" aria-hidden="true"></canvas>
        <ol>{''.join(items)}</ol></div>'''


# Offline snapshot. Project keys reuse the paper records so the counts always agree.
IMPACT = json.loads((HERE / 'impact.json').read_text(encoding='utf-8'))
PROJECT_PAPERS = {
    'qwen25-vl': 'IWHjjKOFINEC', 'qwen3-vl': 'ldfaerwXgEUC',
    'videollama2': 'Wp0gIr-vW9MC', 'videollama3': 'ZeXyd9-uunAC',
    'rynn': 'M05iB0D1s5AC', 'neso': 'UxriW0iASnsC', 'infcl': 'r0BpntZqJG4C',
}


SCHOLAR_URL = f"https://scholar.google.com/citations?hl=en&user={IMPACT['scholar']}&view_op=list_works"
STAR_PROJECTS = ('neso', 'rynn', 'videollama2', 'videollama3')
STAR_REPOS = sorted({record['repo'] for record in IMPACT['papers'].values()
                     if record['scholar'] in {PROJECT_PAPERS[k] for k in STAR_PROJECTS}})


# Decorative resource icons use local assets.
ICONS = {
    'project': (
        '<svg class="resource-icon globe" viewBox="0 0 24 24" width="18" height="18" '
        'fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9.5"/><ellipse cx="12" cy="12" rx="4.1" ry="9.5"/>'
        '<path d="M2.5 12h19"/></svg>'
    ),
    'paper': '<i class="resource-icon arxiv" aria-hidden="true"></i>',
    'code': '<i class="resource-icon github" aria-hidden="true"></i>',
    'hf': '<img class="resource-icon hf" src="media/huggingface.svg" width="20" height="19" alt="">',
}


def resource_label(label, url):
    if label in ('论文', 'Paper'):
        icon = ICONS['paper']
    elif label in ('项目主页', 'Project'):
        icon = ICONS['project']
    elif label in ('代码', 'Code', 'GitHub'):
        icon = ICONS['code']
    elif url.startswith('https://huggingface.co/'):
        icon = ICONS['hf']
    else:
        return label
    return icon + label


def metrics(zh, scholar=None, repo=None):
    links = []
    date = IMPACT['as_of']
    if scholar:
        user = IMPACT['scholar']
        url = f'https://scholar.google.com/citations?view_op=view_citation&amp;user={user}&amp;citation_for_view={user}:{scholar}'
        count = IMPACT['citations'][scholar]
        label = '引用' if zh else ('Citation' if count == 1 else 'Citations')
        links.append(f'<a href="{url}" title="Google Scholar · {date}"><i class="ai ai-google-scholar" aria-hidden="true"></i><b>{count:,}</b> {label}</a>')
    if repo:
        count = IMPACT['stars'][repo]
        date = IMPACT['stars_as_of']
        shared = {'QwenLM/Qwen3-VL': 'Qwen-VL', 'QwenLM/Qwen3.8': 'Qwen3.8',
                  'alibaba-damo-academy/PixelRefer': 'PixelRefer'}.get(repo)
        label = 'GitHub Stars'
        if shared:
            label = shared + (' 共享仓库' if zh else ' shared repo')
        links.append(f'<a href="https://github.com/{repo}/stargazers" title="{repo} · GitHub Stars · {date}"><i class="star" aria-hidden="true">★</i><b>{count:,}</b> {label}</a>')
    return '<div class="impact">' + ''.join(links) + '</div>' if links else ''


def introduction(template, linked=True):
    def project(key, name):
        return f'<a href="#{key}">{name}</a>' if linked else name

    video = [('videollama2', 'VideoLLaMA 2'), ('videollama3', 'VideoLLaMA 3'),
             ('qwen25-vl', 'Qwen2.5-VL'), ('qwen3-vl', 'Qwen3-VL')]
    return template.format(
        video=' / '.join(project(*item) for item in video),
        brain=project('rynn', 'RynnBrain 1.1'),
        coding=project('qwen35', 'Qwen3.5'),
        agent=project('neso', 'Neso'),
    )


def intro_metrics():
    stars = sum(IMPACT['stars'][repo] for repo in STAR_REPOS)
    return f'''<a href="{escape(SCHOLAR_URL)}" title="Google Scholar · {IMPACT['profile_as_of']}" data-scholar="{IMPACT['scholar']}">
          <i class="ai ai-google-scholar" aria-hidden="true"></i><b>{IMPACT['profile_citations']:,}</b> Citations</a>
        <a href="https://github.com/clownrat6" title="GitHub · {IMPACT['stars_as_of']}" data-repos="{' '.join(STAR_REPOS)}">
          <i class="github" aria-hidden="true"></i><b>{stars:,}</b> Stars</a>'''


def project_metrics(key, zh):
    if key == 'qwen35':
        return metrics(zh, repo='QwenLM/Qwen3.8')
    record = next(p for p in IMPACT['papers'].values() if p['scholar'] == PROJECT_PAPERS[key])
    return metrics(zh, **record)


def paper_metrics(match, zh):
    block = match.group()
    title = re.search(r'<a href="[^"]+">([^<]+)</a>', block)
    if not title:
        return block
    record = IMPACT['papers'].get(unescape(title[1]))
    if not record:
        return block
    # Add the paper mark only after matching the original title to Scholar.
    block = block[:title.start(1)] + ICONS['paper'] + block[title.start(1):]
    def decorate(m):
        url, label = m.groups()
        label = resource_label(label, url)
        return f'<a class="paper-resource" href="{url}">{label}</a>'
    block = re.sub(r'<a href="(https://(?:github.com/|huggingface.co/)[^"]+)">(?:<strong>)?([^<]+)(?:</strong>)?</a>',
                   decorate, block)
    # Let resource links wrap individually without stranded separators.
    def resource_row(m):
        return '<p class="paper-links">' + re.sub(r'\s*\|\s*', ' ', m[1]) + '</p>'
    block = re.sub(r'<p>(<a [^>]*>(?:<strong>Project</strong>|<i class="resource-icon github").*?)</p>',
                   resource_row, block, flags=re.S)
    block = block.replace('<strong>Project</strong>', ICONS['project'] + 'Project')
    i = block.rfind('</')
    return block[:i].rstrip() + metrics(zh, **record) + block[i:]


# Transcribed from the final frame of the official silent demo.
SHIP_CAPTION = {
    'en': (
        'The video captures a dynamic and whimsical scene of miniature pirate ships navigating through turbulent, frothy waves of coffee. '
        'The ships, intricately designed with sails billowing and flags flying, appear to be on an adventurous journey across the foamy sea.',
        'The ships are detailed with rigging and masts, adding to the authenticity of the scene. '
        'The entire spectacle is a playful and imaginative depiction of maritime adventure, all within the confines of a cup of coffee.',
    ),
    'zh': (
        '视频里是一幅生动又奇妙的景象。几艘微型海盗船在咖啡掀起的浪涛中穿行，四周泡沫翻涌。'
        '这些船做工精巧，船帆鼓起，旗帜飘扬，仿佛正穿越这片满是泡沫的海洋，踏上一场冒险之旅。',
        '船上的索具和桅杆也刻画得十分细致，让这一幕显得格外真实。'
        '这场海上冒险充满童趣和想象力，而这一切，竟都发生在一杯咖啡里。',
    ),
}


def ship_caption(zh):
    paragraphs = []
    for lang, text in SHIP_CAPTION.items():
        hidden = '' if (lang == 'zh') == zh else ' hidden'
        paragraphs.append(f'<span lang="{lang}"{hidden}>' + '<br>'.join(text) + '</span>')
    return '<span id="ship-caption">' + ''.join(paragraphs) + '</span>'


def video_chat(model, prompt, reply, note):
    return f'''<div class="q-chat">
      <div class="q-prompt">{prompt}</div>
      <div class="q-reply">
        <strong>{model} <small>{note}</small></strong>
        <p>{reply}</p>
      </div>
    </div>'''


def pouring(zh, links):
    def t(cn, en):
        return cn if zh else en

    start, end = 25.6, 34.6

    def stamp(label, seconds):
        return f'<button type="button" class="stamp" data-jump="{seconds}" aria-label="{label} {seconds} s">{seconds}{t(" 秒"," s")}</button>'

    first = stamp(t('定位到预测起点','Jump to predicted start'), start)
    last = stamp(t('定位到预测终点','Jump to predicted end'), end)
    reply = t(f'男子从 {first} 开始往杯中倒可乐，到 {last} 结束。',
              f'The man poured the cola into the cup from {first} to {last}.')
    return f'''<article id="videollama3" class="project-card" aria-labelledby="videollama3-name" data-offset="24" data-start="{start}" data-end="{end}">
      <header class="module-head"><h3 id="videollama3-name">VideoLLaMA 3</h3><span>{t('视频时序定位','Temporal grounding')}</span>{project_metrics('videollama3', zh)}</header>
      <div class="study">
        <figure>
          <div class="pour-player">
            <video controls muted playsinline preload="none" aria-label="{t('倒可乐 · 原片第 24 至 36 秒','Pouring cola · seconds 24 to 36')}"
                   src="media/projects/videollama3.mp4"></video>
            <span>{t('原片','Source')} <time>00:24.0</time></span>
            <span class="in-range" hidden>{t('模型预测区间内','Within prediction')}</span>
          </div>
          <div class="pour-timeline">
            <div class="pour-strip">
              <img loading="lazy" draggable="false" src="media/projects/cola-strip.jpg" alt="">
              <i aria-hidden="true"></i>
              <input hidden type="range" min="24" max="36" value="24" step="0.1" aria-label="{t('动作开始时间（秒）','Start in seconds')}">
              <input hidden type="range" min="24" max="36" value="36" step="0.1" aria-label="{t('动作结束时间（秒）','End in seconds')}">
            </div>
            <div class="pour-band"></div>
            <div class="pour-scale"><span>24s</span><button type="button" data-jump="{start}">{start}s</button><button type="button" data-jump="{end}">{end}s</button><span>36s</span></div>
          </div>
          <figcaption>{t('高亮为模型预测的倒可乐时段，点击时间戳查看对应画面。','The highlight marks the predicted pour. Select a timestamp to inspect the frame.')}</figcaption>
          <div class="pour-result" hidden>
            <div class="pour-line">
              <span>{t('你的标注','Your range')}</span><time>24.0 – 36.0 s</time>
              <button type="button" data-replay="user">{t('回放','Replay')}</button>
            </div>
            <div class="pour-note" role="status">
              <span>{t('拖动蓝色手柄标注','Drag the blue handles')}</span>
              <span hidden>{t('与预测重合','Overlap')} <b></b></span>
              <button type="button" class="reset">{t('重置','Reset')}</button>
            </div>
          </div>
        </figure>
        <div class="video-dialogue">
          {video_chat('VideoLLaMA 3', t('男子什么时候把可乐倒进杯子？请给出开始和结束时间。','When does the man pour cola into the cup? Give the start and end times.'), reply, t('官方示例回答','Published answer'))}
          <div class="pour-actions">
            <button type="button" data-replay="model"><i aria-hidden="true"></i>{t('播放预测片段','Play prediction')}</button>
            <button type="button" class="compare" aria-expanded="false" data-close="{t('收起标注','Close comparison')}">{t('自己标注对比','Compare yours')}</button>
          </div>
          {links}
        </div>
      </div>
    </article>'''


def neso(zh):
    def t(cn, en):
        return cn if zh else en
    return f'''<article id="neso" aria-labelledby="neso-name">
      <header class="module-head"><h3 id="neso-name">Neso</h3><span>Robot Use Agent</span>{project_metrics('neso', zh)}</header>
      <video id="film" width="800" controls playsinline preload="metadata" aria-label="{t('Neso 真机演示','Neso robot demo')}">
        <source src="media/neso.webm" type="video/webm"/>
        <source src="media/neso.mp4" type="video/mp4"/>
        <a href="https://github.com/user-attachments/assets/1fe94c18-422e-4e0f-9e0d-1c49006917f1">{t('观看演示','Watch demo')}</a>
      </video>
      <div class="feature-links neso-resources">
        <a class="out" href="https://arxiv.org/abs/2612.02557">{ICONS['paper']}{t('论文','Paper')}</a>
        <a class="out" href="https://github.com/molinx-ai/Neso">{ICONS['code']}{t('代码','Code')}</a>
        <a class="out" href="https://molinx.com/research/neso/">{ICONS['project']}{t('项目主页','Project')}</a>
        <a class="out" href="https://huggingface.co/collections/molinx-ai/neso">{ICONS['hf']}Hugging Face</a>
        <a class="out" href="https://huggingface.co/datasets/molinx-ai/neso-distillation-18k">{ICONS['hf']}Dataset</a>
      </div>
    </article>'''


# Media and outputs from the project teams. Preview crops are CSS only.
SHOWCASE = {
    'videollama2': ('videollama2.mp4', 'https://github.com/DAMO-NLP-SG/VideoLLaMA2#readme',
                    '静音演示 · 视频描述随画面逐步生成', 'Silent clip · The caption unfolds as the scene changes',
                    '这段静音示例展示模型如何描述微型帆船和杯中泡沫的变化。',
                    'The official silent demo shows a caption unfolding as miniature ships move through the foam.'),
    'videollama3': ('videollama3.mp4', 'https://github.com/DAMO-NLP-SG/VideoLLaMA3/blob/main/inference/notebooks/04_video_understanding.ipynb',
                    '原片节选 · 高亮为模型预测的倒可乐时间段', 'Excerpt · Highlight shows the predicted pouring interval',
                    '官方示例问倒可乐的起止时间，模型回答 25.6–34.6 秒。这里展示原视频第 24–36 秒的静音片段。',
                    'The official example asks when the cola was poured. The model reports 25.6–34.6 s. This muted excerpt spans 24–36 s in the source video.'),
    'rynn': ('rynn.mp4', 'https://alibaba-damo-academy.github.io/RynnBrain/#:~:text=Contact%20Point%20Prediction',
             '蓝色标记 · 接触点和抓取方向', 'Blue markers · Contact points and grasp orientations',
             '对比直立和倾倒的杯子。蓝色标记表示模型针对不同指令和物体状态预测的接触点与抓取方向。',
             'Compare the upright and tipped mugs. Blue markers show the contact points and grasp orientations predicted for the different instructions and object states.'),
    'infcl': ('infcl.png', 'https://github.com/DAMO-NLP-SG/Inf-CLIP#readme',
              '显存开销 · 批量大小与 GPU 数量', 'GPU memory vs. batch size and GPU count',
              '左图改变批量大小，右图改变 GPU 数量。蓝线为 Inf-CL，虚线标出 A800 的显存上限。',
              'The left chart varies batch size and the right chart varies GPU count. Blue marks Inf-CL and the dashed line marks the A800 memory limit.'),
}


def project_media(slug, zh):
    filename, _, cn, en, detail_cn, detail_en = SHOWCASE[slug]
    title, detail = (cn, detail_cn) if zh else (en, detail_en)
    if filename.endswith('.mp4'):
        poster = filename.replace('.mp4', '.jpg')
        loop = ' loop' if slug == 'rynn' else ''
        return f'''<figure>
          <video controls muted playsinline preload="none"{loop} aria-label="{title}"
                 poster="media/projects/{poster}" src="media/projects/{filename}"></video>
          <figcaption>{title}</figcaption>
        </figure>'''
    action = '放大' if zh else 'Enlarge'
    glyph = 'M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15'
    return f'''<figure>
      <a class="preview" href="media/projects/{filename}" aria-haspopup="dialog"
         data-detail="{detail}" aria-label="{action} · {title}">
        <img loading="lazy" src="media/projects/{filename}" alt="{title}">
        <span><svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6"><path d="{glyph}"/></svg></span>
      </a>
      <figcaption>{title}</figcaption>
    </figure>'''


def gallery(zh):
    return f'''<dialog id="gallery" aria-labelledby="gallery-title" aria-describedby="gallery-detail">
      <header><h3 id="gallery-title"></h3><button type="button" aria-label="{'关闭' if zh else 'Close'}">×</button></header>
      <div class="viewer"></div>
      <footer><p id="gallery-detail"></p><a class="out" target="_blank" rel="noopener">{'官方来源' if zh else 'Source'}</a></footer>
    </dialog>'''


QWEN_MODELS = (
    ('qwen25-vl', 'Qwen2.5-VL', '视频问答', 'Video QA'),
    ('qwen3-vl', 'Qwen3-VL', '长视频与时空问答', 'Long video & spatial QA'),
    ('qwen35', 'Qwen3.5', 'Visual Coding', 'Visual Coding'),
)


def qwen_module(zh):
    def t(cn, en):
        return cn if zh else en

    def video(name, label):
        path = 'media/projects/qwen/' + name
        return f'<video controls muted playsinline preload="none" poster="{path}.jpg" src="{path}.mp4" aria-label="{label}"></video>'

    def links(source, code, paper=None):
        items = [(t('官方示例', 'Official example'), source), (t('代码', 'Code'), code)]
        if paper:
            items.append((t('论文', 'Paper'), paper))
        return '<div class="q-links">' + ''.join(
            f'<a class="out{" source" if url==source else ""}" href="{url}" target="_blank" rel="noopener">{resource_label(label, url)}</a>'
            for label, url in items
        ) + '</div>'

    def chat(prompt, model, answer):
        return f'''<div class="q-chat">
          <p class="q-prompt">{prompt}</p>
          <div class="q-reply"><strong>{model}</strong>{answer}</div>
        </div>'''

    v25 = 'https://github.com/QwenLM/Qwen3-VL/tree/d08310cb5126244b4585f8f711b3438896ec400d'
    v3 = 'https://github.com/QwenLM/Qwen3-VL'
    cookbook = v25.replace('/tree/', '/blob/') + '/cookbooks/video_understanding.ipynb'
    tabs = ''.join(f'<a href="#{key}" id="tab-{key}">{name}<small>{cn if zh else en}</small></a>'
                   for key, name, cn, en in QWEN_MODELS)
    highlights = [
        (3, '捏扣设计，方便扣合', 'Snap tabs make the lid easy to close'),
        (7, '上下盖扣紧，摇晃时不脱落', 'The lid stays attached when shaken'),
        (16, '盒体耐压，画面展示了砖块承重测试', 'Bricks demonstrate the box’s load capacity'),
    ]
    rows = ''.join(f'<button type="button" data-seconds="{sec}"><time>00:{sec:02d}</time>{cn if zh else en}</button>'
                   for sec, cn, en in highlights)
    stages = [
        ('00:13–00:35', 15, '准备食材与工具', 'Prepare ingredients and tools'),
        ('00:36–06:03', 112, '切洋葱，炒制馅料', 'Chop onions and cook the filling'),
        ('06:04–14:54', 515, '展开面皮，分批包馅', 'Cut the dough and wrap the fillings'),
        ('14:55–19:21', 1010, '把馅饼炸至金黄', 'Fry the pastries until golden'),
        ('19:22–20:27', 1185, '装盘、展示与品尝', 'Plate and taste the pastries'),
    ]
    strip = ''.join(
        f'<button type="button" data-shot="{sec}" aria-label="{cn if zh else en}" aria-pressed="{str(sec==515).lower()}"><img alt="" loading="lazy" src="media/projects/qwen/step{sec}.jpg"><time>{sec//60:02}:{sec%60:02}</time></button>'
        for span, sec, cn, en in stages)
    chapters = ''.join(
        f'<button type="button" data-clip="{sec}" aria-pressed="{str(sec==515).lower()}">'
        f'<time>{span}</time>{cn if zh else en}</button>' for span,sec,cn,en in stages)
    long_chat = chat(t('请按做菜步骤划分视频，标出起止时间。',
                       'What are the main steps in this recipe? Give the start and end of each step.'),
                     'Qwen3-VL', chapters)
    video_source = 'https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/Qwen3-VL/demo/video/demo_cooking.mp4'
    vl_source = 'https://docs.qwenlm.ai/research/qwen3-vl/demos/'
    boxes = [[], [595, 350, 684, 442], [575, 371, 631, 533], [605, 367, 681, 625], [519, 225, 834, 738], [452, 267, 816, 746], [575, 417, 681, 625], [500, 475, 605, 625]]
    frames = ''.join(f'<button type="button" aria-pressed="{str(i==4).lower()}" data-frame="{i}" data-box="{boxes[i]}">{i}s</button>'
                     for i in range(8))
    chat25 = chat(t('请用表格总结一下视频中的商品特点。', 'Summarize the product features in a table.'),
                  'Qwen2.5-VL-7B-Instruct', rows)
    chat3 = chat(t('逐帧定位林间小路上驶向黑衣人的自行车，给出时间和边界框。', 'Locate the bicycle approaching the person in black. Return a timestamp and box for each frame.'),
                 'Qwen3-VL', '<p>'+t('第 0 秒未返回目标框。第 1 至 7 秒的定位结果见红框。', 'No box at 0 s. The red boxes show the predicted position from 1 to 7 s.')+'</p>'+f'<div class="q-frames">{frames}</div>')
    return f'''<article id="qwen" aria-labelledby="qwen-name">
      <header class="module-head"><h3 id="qwen-name">Qwen</h3><span>{t('多模态基础模型','Multimodal foundation models')}</span></header>
      <div class="q-tabs" aria-label="{t('切换模型','Select a model')}">{tabs}</div>
      <section class="q-panel" id="qwen25-vl" aria-labelledby="tab-qwen25-vl">
        {project_metrics('qwen25-vl', zh)}
        <div class="q-pair">
          <figure>{video('box', t('水果包装盒产品视频', 'Fruit container product video'))}
            <figcaption>{t('原视频 · 点击回答中的时间回看对应片段','Source video · Select a timestamp in the answer to replay that scene')}</figcaption></figure>
          <div><h4>{t('哪些画面能说明盒盖扣得牢？','What shows that the lid stays on?')}</h4>
            {chat25}
            <small>{t('官方回答节选整理，时间为回看标记。','Adapted from the cookbook. Timestamps are playback cues.')}</small>
          </div>
        </div>
        <details class="q-extra"><summary>{t('另一则问答 · 什么时候给牛排调味？','Another example · When is the steak seasoned?')}</summary>
          <div><a class="preview" href="media/projects/qwen/steak.jpg" aria-haspopup="dialog" data-detail="{t('官方教程的 64 帧采样图，模型给出的时间范围为 64–72 秒。','64 sampled frames from the cookbook. The model reports 64–72 seconds.')}"><img loading="lazy" src="media/projects/qwen/steak.jpg" alt="{t('牛排烹饪视频采样帧','Steak preparation frames')}"></a>
          {chat(t('视频中给牛排调味的动作发生在什么时候？','When does the steak seasoning take place?'), 'Qwen2.5-VL-7B-Instruct', '<p>'+t('第 64 至 72 秒。','From 64 to 72 seconds.')+'</p>')}</div>
        </details>
        {links(cookbook, v25, 'https://arxiv.org/abs/2502.13923')}
      </section>
      <section class="q-panel" id="qwen3-vl" aria-labelledby="tab-qwen3-vl">
        {project_metrics('qwen3-vl', zh)}
        <div class="q-pair q-long">
          <figure>
            {video('step515', t('烹饪长视频节选', 'Cooking video excerpt'))}
            <div class="strip" role="group" aria-label="{t('选择镜头','Choose a shot')}">{strip}</div>
            <figcaption><span class="excerpt"><span aria-live="polite" id="q-clip-time">08:35–08:41</span> · {t('原片节选','Excerpt')}</span>
              <button type="button" class="q-toggle q-full" data-src="{video_source}" data-back="{t('返回节选','Back to excerpt')}" data-label="{t('完整烹饪视频','Full recipe video')}">{t('完整视频','Full video')} 20:28</button>
              <span role="status" hidden>{t('暂时无法加载完整视频，已返回节选。','The full video is unavailable. Showing the excerpt.')}</span></figcaption>
          </figure>
          <div><h4>{t('20 分钟的烹饪视频里，哪些镜头属于同一步？','Which shots belong to the same step?')}</h4>
            {long_chat}
            <small>{t('官方回答节选 · 点击时间段或缩略图回看 6 秒原片','Select an interval or thumbnail to play a six-second excerpt.')}</small>
          </div>
        </div>
        <div class="q-pair q-spatial">
          <figure>
            <a href="media/projects/qwen/track.jpg" class="preview" aria-haspopup="dialog" data-detail="{t('从左至右、从上至下依次为第 0 至 7 秒。红框来自官方示例。','Read left to right, then top to bottom, from 0 to 7 seconds. Red boxes come from the official example.')}">
              <img loading="lazy" src="media/projects/qwen/track.jpg" alt="{t('自行车逐帧定位','Bicycle grounding by frame')}">
              <span aria-hidden="true">⤢</span>
            </a>
            <figcaption><button type="button" class="q-toggle" data-input="{t('原始输入帧，按第 0 至 7 秒排列。','Original input frames from 0 to 7 seconds.')}" aria-pressed="true" data-on="{t('查看原图','Show input')}" data-off="{t('显示预测框','Show predictions')}">{t('查看原图','Show input')}</button> · {t('点击画面查看全部八帧','Open the image for all eight frames')}</figcaption>
          </figure>
          <div><h4>{t('怎样在每一秒定位同一辆自行车？','Spatiotemporal QA · Where is the bicycle?')}</h4>
            {chat3}
            <output class="q-box" aria-live="polite"></output>
            <small>{t('官方模型输出 · 坐标按 0–1000 归一化','Official model output · Coordinates normalized to 0–1000')}</small>
            <p class="frame-tip">{t('对比第 4 秒和第 7 秒。随着自行车远离镜头，预测框也随之缩小。','Compare 4 s with 7 s. As the bicycle moves away, the predicted box shrinks.')}</p>
          </div>
        </div>

        <div class="q-links">
          <a class="out source" href="{vl_source}video_spatialgrounding1.json" target="_blank" rel="noopener">{t('时空定位输出','Grounding output')}</a>
          <a class="out" href="{vl_source}video_densecap1.json" target="_blank" rel="noopener">{t('长视频原始问答','Long video QA source')}</a>
          <a class="out" href="{v3}" target="_blank" rel="noopener">{ICONS['code']}{t('代码','Code')}</a>
          <a class="out" href="https://arxiv.org/abs/2511.21631" target="_blank" rel="noopener">{ICONS['paper']}{t('论文','Paper')}</a>
        </div>
      </section>
      <section class="q-panel" id="qwen35" aria-labelledby="tab-qwen35">
        {project_metrics('qwen35', zh)}
        <h4>{t('从冰淇淋制作视频生成食谱网页','From ice cream video to HTML recipe')}</h4>
        <p class="q-request">{t('用户指令 · 将视频里的制作过程做成 HTML 网页，加入动画，注重页面美感。','Prompt · Build an HTML page that presents the recipe from this video, with animation and a polished design.')}</p>
        <div class="q-pair">
          <figure>{video('recipe',t('输入视频','Input video'))}<figcaption>{t('输入 · 冰淇淋制作视频','Input · Recipe video')} &nbsp; 01:58</figcaption></figure>
          <figure>{video('page',t('模型生成的网页录屏','Recording of the generated page'))}<figcaption>{t('输出 · HTML 网页录屏','Output · Recording of the HTML page')} &nbsp; 00:06</figcaption></figure>
        </div>
        <div class="q-links"><a class="out source" href="https://qwen.ai/blog?id=qwen3.5#visual-coding">{t('官方示例','Official demo')}</a><a class="out" href="https://github.com/QwenLM/Qwen3.5" target="_blank" rel="noopener">{ICONS['code']}{t('代码','Code')}</a></div>
      </section>
    </article>'''


def project_list(zh):
    def t(cn, en):
        return cn if zh else en

    def resources(key, links):
        source = SHOWCASE[key][1]
        # A project page can also be the source of the demo.
        if (t('项目主页', 'Project'), source.split('#', 1)[0]) in links:
            source = source.split('#', 1)[0]
            items = links
        else:
            items = links + [(t('素材来源', 'Source'), source)]
        return '<div class="project-links">' + ''.join(
            f'<a class="out{" source" if url == source else ""}" href="{url}">{resource_label(label, url)}</a>'
            for label, url in items
        ) + '</div>'

    def solo(key, name, focus, question, idea, links, *, note=None):
        body = video_chat(name, question, idea, note) if note else (
            f'<h4>{question}</h4><p class="study-copy">{idea}</p>')
        return f'''<article id="{key}" class="project-card" aria-labelledby="{key}-name">
          <header class="module-head"><h3 id="{key}-name">{name}</h3><span>{focus}</span>{project_metrics(key, zh)}</header>
          <div class="study">
            {project_media(key, zh)}
            <div class="{'video-dialogue' if note else 'study-text'}">{body}
              {resources(key, links)}</div>
          </div>
        </article>'''

    vl2 = solo('videollama2', 'VideoLLaMA 2', t('音视频联合理解','Audiovisual understanding'),
               t('请详细描述这段视频。','Describe this video in detail.'),
               ship_caption(zh),
               [(t('论文','Paper'), '#paper-videollama2'), (t('代码','Code'), 'https://github.com/DAMO-NLP-SG/VideoLLaMA2'),
                ('Demo', 'https://huggingface.co/spaces/lixin4ever/VideoLLaMA2')],
               note=t('官方演示 · <button type="button" class="caption-switch" aria-controls="ship-caption" data-alt="查看中文译文">查看英文原文</button>',
                      'Official demo · <button type="button" class="caption-switch" aria-controls="ship-caption" data-alt="English original">Chinese translation</button>'))
    vl3 = pouring(zh, resources('videollama3', [(t('论文','Paper'), '#paper-videollama3'),
                                              (t('代码','Code'), 'https://github.com/DAMO-NLP-SG/VideoLLaMA3'),
                                              ('Demo', 'https://huggingface.co/spaces/lixin4ever/VideoLLaMA3')]))
    rynn = solo('rynn', 'RynnBrain 1.1', t('具身理解与跨本体 VLA','Embodied perception and VLA'),
                t('杯子倒了，机械臂还应该从原来的位置抓吗？','Where should the robot grasp a tipped mug?'),
                t('对比上方两个杯子。模型根据物体姿态和指令，同时预测夹爪的接触点和抓取方向。杯柄转向后，合适的抓取方向也随之改变。','Compare the two mugs in the top row. The model uses the pose and instruction to predict both a contact point and an orientation. As the handle turns, so does the grasp.'),
                [(t('论文','Paper'), 'https://arxiv.org/abs/2607.17977'),
                 (t('代码','Code'), 'https://github.com/alibaba-damo-academy/RynnBrain'),
                 (t('项目主页','Project'), 'https://alibaba-damo-academy.github.io/RynnBrain/')])
    infra = solo('infcl', 'Inf-CL', t('训练基础设施 · CVPR 2025 Highlight','Training infrastructure · CVPR 2025 Highlight'),
                 t('批量翻倍，显存开销也要变成四倍吗？','Does doubling the batch require four times the memory?'),
                 t('左图中，批量越大，完整相似度矩阵占用的显存增长越快。蓝线是 Inf-CL，用分块计算让对比损失的显存需求近似线性增长。','The left plot shows how quickly the full similarity matrix grows. The blue Inf-CL curve grows roughly linearly with batch size by computing the contrastive loss in tiles.'),
                 [(t('论文','Paper'), '#paper-infcl'), (t('代码','Code'), 'https://github.com/DAMO-NLP-SG/Inf-CLIP')])
    return f'''{qwen_module(zh)}
    <div class="works solo">{vl2}</div>
    <div class="works solo">{vl3}</div>
    <div class="works solo">{rynn}</div>
    {neso(zh)}
    <div class="works solo">{infra}</div>{gallery(zh)}'''


def recent_publications(zh):
    # New entries not yet included in the original bilingual bibliography.
    def entry(key, badge, title, url, authors, links):
        icon = ICONS['project' if key == 'qwen35' else 'paper']
        resources = ' '.join(
            f'<a class="paper-resource" href="{href}">{resource_label(label, href)}</a>'
            for label, href in links)
        return f'''<div class="paper-box" id="paper-{key}"><div class="badge">{badge}</div>
<div class="paper-box-text">
    <p><a href="{url}">{icon}{title}</a><br />{authors}</p>
    <p class="paper-links">{resources}</p>
    {project_metrics(key, zh)}
</div></div>'''

    def report(key, badge, arxiv, authors, project, extra=()):
        title, record = next((title, p) for title, p in IMPACT['papers'].items()
                             if p['scholar'] == PROJECT_PAPERS[key])
        links = [('Project', project), ('Code', 'https://github.com/' + record['repo']), *extra]
        return entry(key, badge, title, 'https://arxiv.org/abs/' + arxiv,
                     authors.replace(NAME, f'<strong>{NAME}</strong>'), links)

    return '\n'.join([
        report('neso', 'Neso', '2612.02557',
               'Kehan Li, Kun Xiang, Zesen Cheng, Pengchong Qiao, Minghao Zhu, …, Deli Zhao, Mingxiu Chen',
               'https://molinx.com/research/neso/',
               [('Hugging Face', 'https://huggingface.co/collections/molinx-ai/neso'),
                ('Dataset', 'https://huggingface.co/datasets/molinx-ai/neso-distillation-18k')]),
        report('rynn', 'RynnBrain 1.1', '2607.17977',
               'Kehan Li, Bohan Hou, Minghao Zhu, Tianyi Zhang, Zesen Cheng, Zhikai Wang, …, Mingxiu Chen, Deli Zhao',
               'https://alibaba-damo-academy.github.io/RynnBrain/'),
        entry('qwen35', 'Qwen3.5 Blog',
              'Qwen3.5：迈向原生多模态智能体' if zh else 'Qwen3.5: Towards Native Multimodal Agents',
              'https://qwen.ai/blog?id=qwen3.5', 'Qwen Team',
              [('Code', 'https://github.com/QwenLM/Qwen3.5'), ('Visual Coding', '#qwen35')]),
        report('qwen3-vl', 'Qwen3-VL', '2511.21631',
               'Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, …, Yuanzhi Zhu, Ke Zhu',
               'https://qwen.ai/blog?id=qwen3-vl', [('Video QA', '#qwen3-vl')]),
    ])


def papers(zh):
    heading = ('<h2 id="-图像视频分割">🧩 图像/视频分割</h2>' if zh else
               '<h2 id="-imagevideo-segmentation">🧩 Image/Video Segmentation</h2>')
    html = (CONTENT / 'publications.html').read_text(encoding='utf-8')
    html = html.replace('{{segmentation}}', heading).strip()
    html = re.sub(r'<div class="paper-box-text">.*?</div>|<li>.*?</li>',
                  lambda m: paper_metrics(m, zh), html, flags=re.S)
    html = recent_publications(zh) + html
    split = html.index('<h2')
    label = '更多论文' if zh else 'More publications'
    less = '收起论文' if zh else 'Show fewer'
    return f'{html[:split]}<details><summary><span>{label}</span><span>{less}</span></summary>{html[split:]}</details>'


def asset(filename):
    return f"{filename}?v={sha256((HERE / filename).read_bytes()).hexdigest()[:10]}"


def render(lang: str) -> str:
    c = EXTRA[lang]
    zh = lang == "zh"
    publications = papers(zh)
    cv = (CONTENT / f'cv-{lang}.html').read_text(encoding='utf-8').strip()
    metrics_date = min(IMPACT['as_of'], IMPACT['stars_as_of'])
    nav = ''.join(f'<a href="{href}">{label}</a>' for label, href in c['nav'])
    switch_href = "en.html" if lang == "zh" else "index.html"
    prev_label, next_label = ('上一阶段', '下一阶段') if lang == 'zh' else ('Previous stage', 'Next stage')
    return f'''<!doctype html>
<html lang="{'zh-CN' if lang == 'zh' else 'en'}">
<head>
  <meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="description" content="{NAME} · {escape(introduction(c['bio'], linked=False))}" />
  <title>{NAME}</title>
  <link rel="icon" href="{asset('zesen.png')}" type="image/png" sizes="32x32" />
  <link rel="icon" href="{asset('zesen.svg')}" type="image/svg+xml" sizes="any" />
  <link rel="stylesheet" href="assets/css/academicons.css" />
  <link rel="stylesheet" href="{asset('style.css')}" />
  <script>try{{if(localStorage.getItem('folio-orbit-theme')==='light')document.documentElement.dataset.theme='light'}}catch(e){{}}</script>
  <script defer src="{asset('satin.js')}"></script>
  <script defer src="{asset('trajectory.js')}"></script>
  <script defer src="{asset('homepage.js')}"></script>
</head>
<body>
  <header class="site-header"><div class="header-inner">
    <a class="site-name" href="#about"><svg viewBox="0 0 44 44" aria-hidden="true"><defs><linearGradient id="brand" x1="0" y1="0" x2=".75" y2="1"><stop stop-color="#f7faff"/><stop offset=".36" stop-color="#9caaca"/><stop offset=".55" stop-color="#ccf8ff"/><stop offset="1" stop-color="#a7a6cf"/></linearGradient></defs><g fill="url(#brand)"><path d="M6 7H41L15 33H4L25 12H1Z"/><path d="M22 33L40 15L35 32L30 37H2L5 34H21Z"/></g></svg>{NAME}</a>
    <nav aria-label="Main navigation">{nav}</nav>
    <div class="header-actions"><a href="{switch_href}" class="language-link"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9.4"/><ellipse cx="12" cy="12" rx="4" ry="9.4"/><path d="M3 12H21"/></svg>{c['switch']}</a><button class="theme-toggle" type="button" aria-label="Toggle color theme" title="Toggle color theme"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2.2 2.2m11.6 11.6L20 20M4 20l2.2-2.2M17.8 6.2 20 4"/></svg></button></div>
  </div></header>
  <main id="about" class="main-content">
    <section class="intro-section">
      <div class="silk" aria-hidden="true"><canvas></canvas></div>
      <div class="intro-main"><h1 class="wordmark">{NAME}</h1>
        <p class="affiliation">{c['affiliation']}</p>
        <p class="intro-projects">{introduction(c['bio'])}</p>
        <div class="intro-links">{intro_metrics()}
        <a href="mailto:cyanlaser@stu.pku.edu.cn"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="4.5" width="20" height="15" rx="3"/><path d="m3 6 9 7 9-7"/></svg>Email</a></div>
      </div>
      <div class="portrait"><div class="inlay"></div><img src="images/ice.png" alt="Profile avatar" /></div>
    </section>
    <section id="research" class="section-block">
      <div class="section-head"><h2>{c['research']}</h2>
        <div class="controls">
          <button class="motion" data-play="{'播放动画' if zh else 'Play animation'}" data-pause="{'暂停动画' if zh else 'Pause animation'}">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3L17 10L5 17Z"/><path d="M5 3H8.5V17H5ZM12 3H15.5V17H12Z"/></svg>
          </button>
          <button class="prev" aria-label="{prev_label}">←</button><button class="next" aria-label="{next_label}">→</button>
        </div>
      </div>
      <p class="section-note">{c['research_note']}</p>
      <div class="rail" tabindex="0" role="region" aria-label="{c['research']}">{trajectory(zh)}</div>
      <div class="infra"><span>{'训练基础设施' if zh else 'Training infrastructure'}</span><a href="#infcl">Inf-CL</a></div>
    </section>
    <section id="projects" class="section-block"><div class="section-head"><h2>{c['projects']}</h2><div class="index-links"><a href="#qwen">Qwen</a><a href="#videollama2">VideoLLaMA 2</a><a href="#videollama3">VideoLLaMA 3</a><a href="#rynn">RynnBrain</a><a href="#neso">Neso</a><a href="#infcl">Inf-CL</a></div></div>{project_list(zh)}</section>
    <section id="publications" class="section-block"><div class="section-head"><h2>{c['publications']}</h2><small class="metrics-date">Google Scholar · GitHub &nbsp; / &nbsp; {metrics_date}</small></div><div class="original-content">{publications}</div></section>
    <section id="cv" class="section-block"><h2>{c['background']}</h2><div class="cv-grid">{cv}</div></section>
  </main>
  <footer class="site-footer"><div class="footer-inner">
    <span>© 2026 {c['footer']}</span>
    <div class="traffic" hidden title="{'全站访客估计数与页面浏览量' if zh else 'Estimated site visitors and page views'} · Vercount">
      <span><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3.5"/><path d="M2 20v-1a7 6 0 0 1 14 0v1M16 5a3.5 3.5 0 0 1 0 6.5M18 14a6 6 0 0 1 4 6"/></svg>{'访客' if zh else 'Visitors'} <b data-visitors></b></span>
      <span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12Q12 -3 22 12Q12 27 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>{'浏览' if zh else 'Views'} <b data-views></b></span>
    </div>
    <a href="#about">↑ {c['back']}</a>
  </div></footer>
</body></html>'''


def page_html(lang):
    return '\n'.join(line.rstrip() for line in render(lang).splitlines()) + '\n'


def main() -> None:
    import argparse
    from datetime import datetime, timedelta, timezone
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--refresh-metrics', action='store_true', help='Refresh all publication and project counts now')
    group.add_argument('--offline', action='store_true', help='Build only from the checked-in snapshot')
    args = parser.parse_args()
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    if not args.offline:
        from refresh_metrics import refresh
        refresh(HERE / 'impact.json', IMPACT, SCHOLAR_URL, NAME, today, args.refresh_metrics)
    for lang, name in (("zh", "index.html"), ("en", "en.html")):
        output = HERE / name
        page = page_html(lang)
        output.write_text(page, encoding="utf-8")
        count = page.count('class="paper-box"')
        print(f"{name}: {count} featured entries plus the bibliography")


if __name__ == "__main__":
    main()
