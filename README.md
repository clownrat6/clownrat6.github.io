# Zesen Cheng · Research homepage

The repository root serves [Chinese](index.html) and [English](en.html). Both pages work as static files. Python 3.9+ and its standard library are sufficient to rebuild them.

## Preview

Run these commands from the repository root.

```sh
python3 build.py --offline
python3 -m unittest discover -s tests
python3 -m http.server 8766 --bind 127.0.0.1
```

Open [the Chinese page](http://127.0.0.1:8766/) or [the English page](http://127.0.0.1:8766/en.html). The shortcut `./run_server.sh` runs the offline build and starts the same preview.

## Editing

- Edit the biography, research trajectory, projects and latest publications in `build.py`. Earlier publications live in `content/publications.html`. The two CV fragments live in `content/cv-zh.html` and `content/cv-en.html`.
- Edit styles in `style.css`, player interactions in `homepage.js`, the satin background in `satin.js` and the four research scenes in `trajectory.js`.
- Rebuild both HTML pages after changing the source. Commit the generated pages with the source. Offline builds reuse `impact.json`. The workflow checks that the generated files match.
- The Neso player uses a local WebM with an MP4 fallback. Qwen video clips are local and the optional full recipe is remote. Only still images open in the gallery.
- VideoLLaMA 3 uses eight frames at 1.5 s intervals. Its time selection compares a visitor's interval with the published answer. The displayed time includes a 24 s offset.

## Publishing and metrics

In the repository’s **Settings → Pages**, select **GitHub Actions** as the source. The [Pages workflow](.github/workflows/pages.yml) runs on pushes to main, manual dispatch on main and daily at 09:17 Asia/Shanghai. The deployment includes only static site assets. It requires no Scholar secret. The separate GitHub profile README workflow is manual only and is independent of this site.

`python3 build.py` refreshes metrics that predate the current day in Shanghai. Use `python3 build.py --refresh-metrics` to force a refresh. The script reads the [public Scholar profile](https://scholar.google.com/citations?hl=en&user=Jkkp8JAAAAAJ&view_op=list_works) and GitHub API. It matches publications by Scholar ID and obtains repository star counts by canonical repository name. The headline uses the profile's all-time total and the sum for Neso, RynnBrain, VideoLLaMA 2 and VideoLLaMA 3. All other publication and project counters are independent.

The workflow caches the snapshot between builds. A missing or incomplete source preserves its prior values and date. If the cache expires, the committed snapshot is the fallback. Scheduled updates publish the generated pages without committing changes to main.

## Visitor counter

The footer shows [Vercount](https://www.vercount.one/) site visitors and page views for both languages. Only the production origin sends requests. A page load sends the origin, path and a first-visit flag, without query strings, fragments or referrer. The provider receives the browser's network address. A first-party, one-year cookie marks returning browsers. The count estimates visitors, since different devices, cookie resets and blocked requests affect it.

Local previews, Global Privacy Control and Do Not Track skip counting. The footer hides the counters if the request fails. Changing sections within a page does not count another view.

## Project media provenance

The Qwen panels replay public examples with condensed or translated prompts, outputs and editorial commentary. They do not call any inference service. Local video copies are muted H.264 transcodes. Posters are frames from the corresponding sources.

- [Qwen2.5-VL official video notebook](https://github.com/QwenLM/Qwen3-VL/blob/d08310cb5126244b4585f8f711b3438896ec400d/cookbooks/video_understanding.ipynb) sections 1 and 3. The fruit container [source video](https://duguang-labelling.oss-cn-shanghai.aliyuncs.com/qiansun/video_ocr/videos/50221078283.mp4) uses editorial playback cues. The steak image is the original 64-frame JPEG in the notebook.
- [Qwen3-VL step intervals and response](https://docs.qwenlm.ai/research/qwen3-vl/demos/video_densecap1.json). Five six-second excerpts from [the full recipe video](https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/Qwen3-VL/demo/video/demo_cooking.mp4) start at 15, 112, 515, 1010 and 1185 seconds. The response intervals and excerpt positions are separate.
- [Qwen3-VL spatial grounding](https://docs.qwenlm.ai/research/qwen3-vl/demos/video_spatialgrounding1.json). The original input and output sheets and bounding boxes are from the same example. The page crops one timestamp at a time using CSS. The original eight-frame cookbook image qwen.jpg is no longer loaded.
- [Qwen3.5 Visual Coding](https://qwen.ai/blog?id=qwen3.5#visual-coding), Video to HTML. [Input](https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/video/ytb_U4fpgNMw5aY.mp4) and [recorded output](https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/video/ytb_U4fpgNMw5aY_res.mov) are independent clips, with no model-generated JavaScript executed.
- [VideoLLaMA 2](https://github.com/DAMO-NLP-SG/VideoLLaMA2#readme) — [caption demo](https://github.com/DAMO-NLP-SG/VideoLLaMA2/assets/18526640/e0e7951c-f392-42ed-afad-b2c7984d3e38), H.264 transcode of the silent WebM.
- [VideoLLaMA 3 temporal grounding](https://github.com/DAMO-NLP-SG/VideoLLaMA3/blob/main/inference/notebooks/04_video_understanding.ipynb) — [cola.mp4](https://raw.githubusercontent.com/DAMO-NLP-SG/VideoLLaMA3/main/inference/notebooks/visuals/cola.mp4), muted excerpt at 24–36 seconds. The times in the caption are the published model output.
- [RynnBrain 1.1](https://alibaba-damo-academy.github.io/RynnBrain/) — Contact Point Prediction, [contactpoint2.gif](https://raw.githubusercontent.com/alibaba-damo-academy/RynnBrain.github.io/main/assets1.1/contactpoint2.gif), transcoded to a silent loop.
- [Neso](https://github.com/molinx-ai/Neso) — [full demo](https://github.com/user-attachments/assets/1fe94c18-422e-4e0f-9e0d-1c49006917f1) stored as media/neso.webm.
- [Inf-CL](https://github.com/DAMO-NLP-SG/Inf-CLIP#readme) — original [two-panel memory chart](https://github.com/user-attachments/assets/11c5cc32-aac2-497d-bbc1-33e065a71be0).

The video posters are frames from their respective clips. Public availability
and source attribution do not establish redistribution rights. Check media permissions
before public deployment.

VideoLLaMA 2's example question was written for the page. The answer pairs the full
English caption from the final frame of the silent demo with a Chinese translation.

Paper links use the [arXiv mark from Simple Icons](https://cdn.jsdelivr.net/npm/simple-icons@v13/icons/arxiv.svg).
Code links use the local Font Awesome font. The [Hugging Face logo](https://huggingface.co/brand)
for demos, papers, models and datasets is stored in `media/huggingface.svg`.
