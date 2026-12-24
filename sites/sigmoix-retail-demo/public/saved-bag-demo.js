(() => {
  'use strict';
  const video = document.querySelector('#bag-alarm-video');
  const review = document.querySelector('#review-video');
  const recorded = document.querySelector('#pre-recorded');
  const jump = document.querySelector('#bag-alarm-jump');
  const status = document.querySelector('#bag-alarm-status');
  let cueTime = null;
  function ready() {
    jump.disabled = cueTime === null || !Number.isFinite(video.duration) || video.duration < cueTime;
  }
  fetch('assets/bag-placement-demo.json').then(response => {
    if (!response.ok) throw Error('Demo details unavailable.');
    return response.json();
  }).then(data => {
    if (data.schema_version !== 1 || !Number.isFinite(data.review_cue_seconds) || data.review_cue_seconds < 0 || data.review_cue_seconds >= data.duration_seconds) throw Error('Invalid demo timing.');
    cueTime = data.review_cue_seconds;
    ready();
  }).catch(() => { status.textContent = 'Use the video controls to watch the saved demo with sound.'; });
  video.addEventListener('loadedmetadata', ready);
  video.addEventListener('error', () => {
    jump.disabled = true;
    status.textContent = 'The preview could not load. Use Download this video to open the saved file.';
  });
  jump.addEventListener('click', () => {
    if (jump.disabled) return;
    video.currentTime = Math.max(0, cueTime - 1.5);
    video.play().catch(() => { status.textContent = 'Press Play in the video controls to continue.'; });
  });
  video.addEventListener('play', () => review.pause());
  review.addEventListener('play', () => video.pause());
  review.addEventListener('sigmoix:recorded-sourcechange', () => video.pause());
  new MutationObserver(() => { if (recorded.hidden) video.pause(); }).observe(recorded, { attributes: true, attributeFilter: ['hidden'] });
  document.addEventListener('visibilitychange', () => { if (document.hidden) video.pause(); });
  window.addEventListener('pagehide', () => video.pause());
})();
