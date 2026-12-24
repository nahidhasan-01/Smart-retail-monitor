(() => {
  'use strict';

  const video = document.querySelector('#review-video');
  const canvas = document.querySelector('#overlay');
  const context = canvas.getContext('2d');
  const confidence = document.querySelector('#confidence');
  const confidenceValue = document.querySelector('#confidence-value');
  const boxCount = document.querySelector('#box-count');
  const boxDescription = document.querySelector('#box-description');
  const frameClock = document.querySelector('#frame-clock');
  const videoBadge = document.querySelector('#video-badge');
  const dataMessage = document.querySelector('#data-message');
  const uploadButton = document.querySelector('#upload-recorded-video');
  const fileInput = document.querySelector('#recorded-file');
  const sampleButton = document.querySelector('#use-sample-video');
  const uploadStatus = document.querySelector('#recorded-upload-status');
  const dropzone = document.querySelector('#recorded-dropzone');
  const sourceName = document.querySelector('#recorded-source-name');
  const sourceInfo = document.querySelector('#recorded-source-info');
  let activeObjectUrl = null;
  let pendingUpload = null;
  let uploadGeneration = 0;
  const classDetails = {
    person: { label: 'Person', color: '#69b8ff', input: 'person' },
    held_product: { label: 'Product', color: '#c9fb69', input: 'product' },
    shopping_basket: { label: 'Basket', color: '#efa6f5', input: 'basket' },
    personal_bag: { label: 'Bag candidate', color: '#ffb45e', input: 'bag' }
  };
  const state = {
    detections: null,
    frameMap: new Map(),
    metrics: null,
    minimumConfidence: Number(confidence.value),
    mode: 'detections',
    source: 'demo',
    demoDetections: null,
    enabled: new Set(['person', 'product', 'basket', 'bag']),
    animationHandle: null,
    callbackType: null
  };

  function formatTime(seconds) {
    const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
    const minutes = Math.floor(safe / 60);
    return `${String(minutes).padStart(2, '0')}:${(safe % 60).toFixed(2).padStart(5, '0')}`;
  }

  function showMessage(message) {
    dataMessage.textContent = message;
    dataMessage.hidden = false;
  }

  function sizeCanvas() {
    const width = video.videoWidth || state.detections?.width || 1280;
    const height = video.videoHeight || state.detections?.height || 720;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    draw();
  }

  function currentDetections(time = video.currentTime) {
    if (state.source === 'local' || !state.detections) return [];
    const fps = Number(state.detections.fps) || 24;
    const total = Number(state.detections.total_frames) || state.detections.frames.length;
    const frameIndex = Math.max(0, Math.min(total - 1, Math.floor(time * fps + 0.00001)));
    const frame = state.frameMap.get(frameIndex);
    if (!frame) return [];
    return frame.detections.filter((detection) => {
      const detail = classDetails[detection.class];
      return detail && state.enabled.has(detail.input) &&
        Number.isFinite(detection.confidence) && detection.confidence >= state.minimumConfidence &&
        Array.isArray(detection.box) && detection.box.length === 4 && detection.box.every(Number.isFinite);
    });
  }

  function drawBox(detection) {
    const detail = classDetails[detection.class];
    const scaleX = canvas.width / state.detections.width;
    const scaleY = canvas.height / state.detections.height;
    const [x1, y1, x2, y2] = detection.box;
    const left = Math.max(0, Math.min(canvas.width, x1 * scaleX));
    const top = Math.max(0, Math.min(canvas.height, y1 * scaleY));
    const right = Math.max(left, Math.min(canvas.width, x2 * scaleX));
    const bottom = Math.max(top, Math.min(canvas.height, y2 * scaleY));
    if (right <= left || bottom <= top) return;
    const fontSize = Math.max(15, Math.round(canvas.width / Math.max(video.clientWidth, 320) * 9));
    const padding = Math.round(fontSize * 0.4);
    const id = detection.track_id != null ? ` #${detection.track_id}` : '';
    const label = `${detail.label}${id}  ${Math.round(detection.confidence * 100)}%`;
    context.font = `600 ${fontSize}px Arial, sans-serif`;
    context.lineWidth = Math.max(2, canvas.width / 560);
    context.strokeStyle = detail.color;
    context.strokeRect(left, top, right - left, bottom - top);
    const labelWidth = Math.min(context.measureText(label).width + padding * 2, canvas.width);
    const labelHeight = fontSize + padding * 2;
    const labelLeft = Math.max(0, Math.min(left, canvas.width - labelWidth));
    const labelTop = top >= labelHeight ? top - labelHeight : top;
    context.fillStyle = detail.color;
    context.fillRect(labelLeft, labelTop, labelWidth, labelHeight);
    context.fillStyle = '#10110f';
    context.textBaseline = 'top';
    context.fillText(label, labelLeft + padding, labelTop + padding);
  }

  function draw(displayTime) {
    const time = Number.isFinite(displayTime) ? displayTime : video.currentTime;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const duration = Number.isFinite(video.duration) ? video.duration : state.source === 'demo' ? 10 : 0;
    frameClock.replaceChildren(document.createTextNode(`${formatTime(time)} / ${formatTime(duration)}`));
    if (state.source === 'local') {
      boxCount.textContent = '—';
      boxDescription.textContent = 'Select Run Analysis to generate detections';
      return;
    }
    if (!state.detections) return;
    const detections = currentDetections(time);
    if (state.mode === 'detections') detections.forEach(drawBox);
    boxCount.textContent = String(detections.length);
    const counts = new Map();
    detections.forEach((item) => counts.set(item.class, (counts.get(item.class) || 0) + 1));
    const descriptions = Object.keys(classDetails)
      .filter((key) => counts.has(key))
      .map((key) => `${counts.get(key)} ${classDetails[key].label.toLowerCase()}${counts.get(key) !== 1 && key !== 'person' ? 's' : ''}`);
    if (counts.get('person') > 1) descriptions[0] = `${counts.get('person')} people`;
    boxDescription.textContent = state.mode === 'original'
      ? 'Recorded candidates · overlays hidden'
      : descriptions.length ? descriptions.join(' · ') : 'No candidates match these filters';
  }

  function stopAnimation() {
    if (state.animationHandle == null) return;
    if (state.callbackType === 'video') video.cancelVideoFrameCallback(state.animationHandle);
    else cancelAnimationFrame(state.animationHandle);
    state.animationHandle = null;
  }

  function animate(mediaTime) {
    draw(mediaTime);
    if (video.paused || video.ended) {
      state.animationHandle = null;
      return;
    }
    if (typeof video.requestVideoFrameCallback === 'function') {
      state.callbackType = 'video';
      state.animationHandle = video.requestVideoFrameCallback((now, metadata) => animate(metadata.mediaTime));
    } else {
      state.callbackType = 'animation';
      state.animationHandle = requestAnimationFrame(() => animate());
    }
  }

  confidence.addEventListener('input', () => {
    state.minimumConfidence = Number(confidence.value);
    confidenceValue.value = `${Math.round(state.minimumConfidence * 100)}%`;
    draw();
  });
  document.querySelectorAll('input[name="class"]').forEach((input) => {
    input.addEventListener('change', () => {
      if (input.checked) state.enabled.add(input.value);
      else state.enabled.delete(input.value);
      draw();
    });
  });
  document.querySelectorAll('[data-mode]').forEach((button) => {
    button.addEventListener('click', () => {
      state.mode = button.dataset.mode;
      document.body.classList.toggle('original-view', state.mode === 'original');
      document.querySelectorAll('[data-mode]').forEach((item) => {
        const active = item.dataset.mode === state.mode;
        item.classList.toggle('active', active);
        item.setAttribute('aria-pressed', String(active));
      });
      videoBadge.replaceChildren();
      const dot = document.createElement('span');
      dot.className = 'status-dot';
      videoBadge.append(dot, state.mode === 'original' ? ' ORIGINAL VIDEO' : ' DETECTION REVIEW');
      draw();
    });
  });
  document.querySelector('#speed').addEventListener('change', (event) => {
    video.playbackRate = Number(event.target.value);
  });
  document.querySelector('#replay').addEventListener('click', async () => {
    video.currentTime = 0;
    try { await video.play(); } catch { showMessage('Press the play button in the video to start playback.'); }
  });
  document.querySelectorAll('[data-seek]').forEach((button) => {
    button.addEventListener('click', async () => {
      video.currentTime = Number(button.dataset.seek);
      const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      document.querySelector('#video-stage').scrollIntoView({ behavior: reducedMotion ? 'instant' : 'smooth', block: 'center' });
      try { await video.play(); } catch { draw(); }
    });
  });
  video.addEventListener('loadedmetadata', () => {
    video.playbackRate = Number(document.querySelector('#speed').value);
    if (state.source !== 'demo') sourceInfo.textContent = `${formatTime(video.duration)} / ${video.videoWidth} × ${video.videoHeight}${state.source === 'analysis' ? ' / 24 FPS' : ''}`;
    sizeCanvas();
  });
  video.addEventListener('play', () => { stopAnimation(); animate(); });
  ['timeupdate', 'seeked', 'seeking', 'pause', 'ended', 'loadeddata'].forEach((event) => video.addEventListener(event, draw));
  video.addEventListener('pause', stopAnimation);
  video.addEventListener('ended', stopAnimation);
  video.addEventListener('error', () => {
    if (state.source === 'local') {
      document.querySelector('#recorded-preview-unavailable').hidden = false;
      sourceInfo.textContent = 'RUN ANALYSIS TO CONVERT';
      return;
    }
    showMessage(state.source === 'demo' ? 'The sample video could not load. Use the annotated video link below to open the video directly.' : 'The processed video could not load. Refresh the page and reopen the saved result.');
  });
  if (typeof ResizeObserver === 'function') new ResizeObserver(sizeCanvas).observe(video);

  function uploadMessage(message, error = false) {
    uploadStatus.textContent = message;
    uploadStatus.classList.toggle('is-error', error);
  }

  function cancelPendingUpload() {
    uploadGeneration += 1;
    if (!pendingUpload) return;
    clearTimeout(pendingUpload.timeout);
    pendingUpload.probe.onloadedmetadata = null;
    pendingUpload.probe.onerror = null;
    pendingUpload.probe.removeAttribute('src');
    pendingUpload.probe.load();
    URL.revokeObjectURL(pendingUpload.url);
    pendingUpload = null;
  }

  function activateSource(kind, url, name, previewSupported = true) {
    video.pause();
    stopAnimation();
    state.source = kind;
    video.dataset.source = kind;
    const local = kind === 'local';
    document.querySelector('#bag-layer').hidden = kind !== 'analysis';
    document.querySelector('#recorded-preview-unavailable').hidden = !local || previewSupported;
    document.querySelector('#replay').disabled = local && !previewSupported;
    video.setAttribute('aria-label', local ? `Preview of ${name}` : 'Ten-second supermarket demonstration video');
    if (kind !== 'demo') video.removeAttribute('poster');
    else video.poster = 'assets/poster.jpg';
    sourceName.textContent = name;
    sourceName.title = name;
    sourceInfo.textContent = local ? 'LOADING VIDEO…' : '10 SEC / 720P / 24 FPS';
    document.querySelector('#recorded-analysis-note').hidden = kind === 'demo';
    document.querySelector('#recorded-analysis-note').textContent = local
      ? 'Preview your recording here. Select Run Analysis to upload it for private processing and generate its detections.'
      : 'Analysis complete. Boxes and confidence scores come from this recording. These experimental detections have not been evaluated against ground-truth labels.';
    document.querySelector('#recorded-annotated-link').hidden = local;
    document.querySelector('#recorded-caption-index').textContent = local ? 'LOCAL VIDEO PREVIEW' : kind === 'analysis' ? 'YOUR VIDEO / AI ANALYSIS' : '01 / INTERACTIVE REVIEW';
    document.querySelector('#recorded-caption-text').textContent = local
      ? 'Play or scrub your recording. Select Run Analysis when you are ready to process it.'
      : 'Play or scrub the video. Filter the recorded predictions to explore what the prototype sees.';
    document.querySelector('#recorded-source-tag').textContent = local ? 'YOUR VIDEO / LOCAL PREVIEW' : kind === 'analysis' ? 'YOUR VIDEO / ANALYZED' : 'SUPERMARKET SAMPLE';
    document.querySelectorAll('input[name="class"], #confidence').forEach(input => { input.disabled = local; });
    document.querySelectorAll('[data-mode]').forEach(button => {
      button.disabled = local;
      if (button.dataset.mode === 'original') button.textContent = kind === 'analysis' ? 'Source' : 'Original';
      const active = button.dataset.mode === (local ? 'original' : state.mode);
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    document.body.classList.toggle('original-view', local || state.mode === 'original');
    document.body.classList.toggle('local-recording', local);
    videoBadge.replaceChildren();
    const dot = document.createElement('span'); dot.className = 'status-dot';
    videoBadge.append(dot, local ? ' LOCAL VIDEO PREVIEW' : state.mode === 'original' ? ' ORIGINAL VIDEO' : ' DETECTION REVIEW');
    document.querySelector('.control-note').textContent = local
      ? 'Run Analysis to enable detection layers and confidence filters for this video.'
      : 'Confidence is a model score. It does not measure accuracy.';
    sampleButton.disabled = kind === 'demo';
    dataMessage.hidden = true;
    context.clearRect(0, 0, canvas.width, canvas.height);
    video.src = url;
    video.load();
    video.dispatchEvent(new Event('sigmoix:recorded-sourcechange'));
    if (!local && !state.detections) {
      boxCount.textContent = '—';
      boxDescription.textContent = 'Sample prediction data is loading or unavailable';
    }
    draw();
  }

  function useSample() {
    cancelPendingUpload();
    const oldUrl = activeObjectUrl;
    activeObjectUrl = null;
    setDetectionData(state.demoDetections);
    activateSource('demo', 'assets/test.mp4', 'Test.mp4');
    video.dispatchEvent(new Event('sigmoix:recording-cleared'));
    document.querySelector('#recorded-annotated-link').href = 'assets/annotated.mp4';
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    fileInput.value = '';
    uploadMessage('Showing the sample demo, Test.mp4.');
  }

  function openRecording(file) {
    cancelPendingUpload();
    if (!file || !file.size) {
      sampleButton.disabled = state.source === 'demo';
      uploadMessage('This file is empty. Choose a recorded video.', true);
      return;
    }
    if (!file.type.startsWith('video/') && !/\.(mp4|mov|webm|m4v|mkv|avi|ogv|ogg|mpeg|mpg|3gp|3g2|ts|mts|m2ts)$/i.test(file.name)) {
      sampleButton.disabled = state.source === 'demo';
      uploadMessage('Choose a video file, such as MP4, WebM or MOV.', true);
      return;
    }
    const request = uploadGeneration;
    video.dispatchEvent(new Event('sigmoix:recording-cleared'));
    const url = URL.createObjectURL(file);
    const probe = document.createElement('video');
    probe.preload = 'metadata';
    sampleButton.disabled = false;
    uploadMessage(`Opening ${file.name}…`);
    function complete(error) {
      if (request !== uploadGeneration || pendingUpload?.probe !== probe) return;
      const dimensions = [probe.videoWidth, probe.videoHeight];
      const duration = probe.duration;
      clearTimeout(pendingUpload.timeout);
      probe.onloadedmetadata = null;
      probe.onerror = null;
      probe.removeAttribute('src');
      probe.load();
      pendingUpload = null;
      const previewSupported = !error && dimensions.every(value => value > 0) && Number.isFinite(duration) && duration > 0;
      const oldUrl = activeObjectUrl;
      activeObjectUrl = url;
      activateSource('local', url, file.name, previewSupported);
      if (!previewSupported) sourceInfo.textContent = 'RUN ANALYSIS TO CONVERT';
      video.dispatchEvent(new CustomEvent('sigmoix:recording-selected', { detail: { file, duration: previewSupported ? duration : null } }));
      if (oldUrl) URL.revokeObjectURL(oldUrl);
      const size = file.size < 1024 * 1024 ? `${(file.size / 1024).toFixed(1)} KB` : `${(file.size / (1024 * 1024)).toFixed(1)} MB`;
      uploadMessage(previewSupported ? `Ready: ${file.name} · ${size}. Preview locally, or select Run Analysis to upload and process it.` : `${file.name} · ${size}. This browser cannot preview the file. Run Analysis can validate and convert supported recordings.`, !previewSupported);
    }
    pendingUpload = { probe, url, timeout: setTimeout(() => complete(true), 20000) };
    probe.onloadedmetadata = () => complete(false);
    probe.onerror = () => complete(true);
    probe.src = url;
    probe.load();
  }

  uploadButton.addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) openRecording(fileInput.files[0]); });
  sampleButton.addEventListener('click', useSample);
  dropzone.addEventListener('dragover', event => {
    if (!Array.from(event.dataTransfer?.types || []).includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    dropzone.classList.add('is-dragging');
  });
  dropzone.addEventListener('dragleave', event => { if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove('is-dragging'); });
  dropzone.addEventListener('drop', event => {
    event.preventDefault();
    dropzone.classList.remove('is-dragging');
    const files = event.dataTransfer?.files;
    if (files?.length === 1) openRecording(files[0]);
    else if (files?.length) uploadMessage('Choose one recorded video at a time.', true);
  });
  document.querySelectorAll('a[href="#evidence"]').forEach(link => link.addEventListener('click', () => {
    if (state.source !== 'demo') useSample();
  }));
  window.addEventListener('pagehide', () => {
    cancelPendingUpload();
    video.pause();
  });
  video.dataset.source = 'demo';
  function setDetectionData(data) {
    state.detections = data;
    state.frameMap = new Map((data?.frames || []).map(frame => [frame.frame, frame]));
  }
  video.addEventListener('sigmoix:analysis-ready', event => {
    const { data, job } = event.detail;
    if (!Array.isArray(data.frames) || data.total_frames !== data.frames.length || data.source_sha256 !== job.result.source_sha256 || data.model_signature !== job.result.model_signature) {
      showMessage('The result could not be verified for this recording. Please retry analysis.');
      return;
    }
    setDetectionData(data);
    activateSource('analysis', job.files['source.mp4'], job.file_name);
    document.querySelector('#recorded-annotated-link').href = job.files['annotated.mp4'];
    document.querySelector('#recorded-annotated-link').hidden = false;
    sourceInfo.textContent = `${formatTime(job.result.video.duration_seconds)} / ${data.width} × ${data.height} / ${data.fps} FPS`;
    uploadMessage(`Showing analysis of ${job.file_name}. Results are private and available for seven days.`);
  });
  video.addEventListener('sigmoix:show-sample', useSample);

  function percentage(number) {
    return Number.isFinite(number) ? `${Math.round(number * 100)}%` : '—';
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function renderMetrics(metrics) {
    const grid = document.querySelector('#metric-cards');
    const evaluation = metrics.evaluation;
    grid.replaceChildren();
    if (!evaluation?.classes) {
      grid.append(element('p', 'metric-placeholder', 'Evaluation results are not available for this sample yet.'));
      document.querySelector('#evaluation-scope').textContent = 'Detection confidence is available in the player. Sample accuracy has not been established.';
      return;
    }
    Object.entries(classDetails).filter(([key]) => key !== 'personal_bag').forEach(([key, detail]) => {
      const scores = evaluation.classes[key];
      const card = element('article', 'metric-card');
      const heading = element('div', 'metric-card-header');
      heading.append(element('h3', '', detail.label), element('span', 'metric-tag', metrics.models?.[key]?.experimental ? 'EXPERIMENTAL' : 'SAMPLE CHECK'));
      const values = element('div', 'metric-values');
      [['precision', 'Precision'], ['recall', 'Recall']].forEach(([field, label]) => {
        const value = element('div', 'metric-value');
        value.append(element('strong', '', percentage(scores?.[field])), element('span', '', label));
        values.append(value);
      });
      const excluded = scores?.excluded_frames ? `\n${scores.excluded_frames} uncertain frames excluded` : '';
      const countText = scores
        ? `${scores.reviewed_frames ?? '—'} reviewed frames · ${scores.tp ?? '—'} matched\n${scores.fp ?? '—'} false detections · ${scores.fn ?? '—'} missed${excluded}`
        : 'No evaluated reference boxes for this class.';
      const counts = element('p', 'metric-counts', countText);
      counts.style.whiteSpace = 'pre-line';
      card.append(heading, values, counts);
      grid.append(card);
    });
    const product = evaluation.classes.held_product;
    const finding = document.querySelector('#sample-finding');
    if (product && product.fn > 0) {
      finding.textContent = `Held-product detection needs improvement: ${product.fn} of ${product.tp + product.fn} clear reference items were missed in this sample. ${product.fp} false detection${product.fp === 1 ? '' : 's'} ${product.fp === 1 ? 'was' : 'were'} recorded.`;
      finding.hidden = false;
    }
    const scope = [];
    if (evaluation.scope) scope.push(evaluation.scope.replace(/\.$/, ''));
    if (!evaluation.human_verified) scope.push('AI-reviewed references; not human verified');
    if (!evaluation.independent_accuracy) scope.push('This does not establish independent accuracy');
    document.querySelector('#evaluation-scope').textContent = `${scope.join('. ')}.`;
    const content = document.querySelector('#methodology-content');
    content.replaceChildren();
    const iou = Number.isFinite(evaluation.match_iou) ? ` at an intersection-over-union threshold of ${evaluation.match_iou}` : '';
    const threshold = Number.isFinite(evaluation.confidence_threshold) ? ` Evaluation uses a fixed ${Math.round(evaluation.confidence_threshold * 100)}% confidence cutoff.` : '';
    content.append(element('p', '', `Predicted boxes are matched to reference boxes${iou}. Each reference can match one prediction. Precision counts matches among predictions; recall counts matches among reference objects.${threshold} The confidence slider filters recorded playback overlays and does not rerun this evaluation.`));
    const modelDescriptions = Object.entries(classDetails).filter(([key]) => key !== 'personal_bag').map(([key, detail]) => `${detail.label}: ${metrics.models?.[key]?.name || 'model information unavailable'}`);
    content.append(element('p', '', `${modelDescriptions.join(' · ')}. The source is a 10-second, 1280 × 720, 24 FPS sample. Processing uses prerecorded predictions; this page does not run a live camera model.`));
    if (metrics.models?.held_product?.postprocessing_note) content.append(element('p', '', metrics.models.held_product.postprocessing_note));
    content.append(element('p', '', 'These development results use a small sample from this clip. Reference boxes are AI-reviewed and not human verified. Object detection does not establish product ownership, completed placement, concealment, or theft. Basket detection is experimental; the previous real-store check exposed false detections around furniture. Sample provenance is unconfirmed.'));
  }

  async function fetchJson(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response.json();
  }

  async function initialize() {
    const results = await Promise.allSettled([fetchJson('data/detections.json'), fetchJson('data/metrics.json')]);
    const [detectionsResult, metricsResult] = results;
    if (detectionsResult.status === 'fulfilled' && Array.isArray(detectionsResult.value.frames)) {
      state.demoDetections = detectionsResult.value;
      if (state.source === 'demo') { setDetectionData(state.demoDetections); sizeCanvas(); }
    } else {
      boxCount.textContent = '—';
      boxDescription.textContent = 'Prediction data unavailable';
      if (state.source === 'demo') showMessage('Detection overlays could not load. You can still watch the source video and open the annotated video.');
    }
    if (metricsResult.status === 'fulfilled') {
      state.metrics = metricsResult.value;
      renderMetrics(state.metrics);
    } else {
      renderMetrics({});
    }
    draw();
  }

  sizeCanvas();
  initialize();
})();
