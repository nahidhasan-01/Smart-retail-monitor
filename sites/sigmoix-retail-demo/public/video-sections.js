(() => {
  'use strict';

  const tabs = [...document.querySelectorAll('[data-video-tab]')];
  const panels = tabs.map(tab => document.getElementById(tab.dataset.videoTab));
  const recordedVideo = document.querySelector('#review-video');
  const liveVideo = document.querySelector('#live-video');
  const startButton = document.querySelector('#start-camera');
  const stopButton = document.querySelector('#stop-camera');
  const cameraSelect = document.querySelector('#camera-select');
  const cameraMessage = document.querySelector('#camera-message');
  const cameraState = document.querySelector('#camera-state');
  const cameraIndicator = document.querySelector('#camera-indicator');
  const placeholder = document.querySelector('#camera-placeholder');
  const badge = document.querySelector('#camera-badge');
  const resolution = document.querySelector('#camera-resolution');
  const recordedSections = [...document.querySelectorAll('.journey-section, #evidence')];
  let selected = 'pre-recorded';
  let stream = null;
  let pending = false;
  let generation = 0;

  function status(label, message, active = false) {
    cameraState.textContent = label;
    cameraMessage.textContent = message;
    cameraIndicator.classList.toggle('is-live', active);
  }

  function stopCamera(message = 'Preview stopped. Select Start camera to reconnect.') {
    generation += 1;
    pending = false;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    liveVideo.pause();
    liveVideo.srcObject = null;
    placeholder.hidden = false;
    badge.hidden = true;
    startButton.disabled = false;
    startButton.firstChild.textContent = 'Start camera ';
    stopButton.disabled = true;
    cameraSelect.disabled = false;
    resolution.textContent = '—';
    status('Camera off', message);
  }

  async function refreshCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const current = stream?.getVideoTracks()[0]?.getSettings().deviceId || cameraSelect.value;
      cameraSelect.replaceChildren(new Option('Default camera', ''));
      devices.filter(device => device.kind === 'videoinput').forEach((device, index) => {
        if (device.deviceId) cameraSelect.add(new Option(device.label || `Camera ${index + 1}`, device.deviceId));
      });
      if ([...cameraSelect.options].some(option => option.value === current)) cameraSelect.value = current;
    } catch { /* Camera preview remains usable if device listing is unavailable. */ }
  }

  async function startCamera() {
    if (selected !== 'live' || pending || stream) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      status('Camera unavailable', 'Your browser cannot open a camera here. Open this website over HTTPS in a browser that supports camera access.');
      return;
    }
    const request = ++generation;
    pending = true;
    startButton.disabled = true;
    startButton.firstChild.textContent = 'Connecting… ';
    stopButton.disabled = false;
    cameraSelect.disabled = true;
    status('Waiting for camera', 'Allow camera access in your browser to start the preview.');
    let opened = null;
    try {
      const videoConstraints = { width: { ideal: 1280 }, height: { ideal: 720 } };
      if (cameraSelect.value) videoConstraints.deviceId = { exact: cameraSelect.value };
      else videoConstraints.facingMode = { ideal: 'environment' };
      opened = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
      if (request !== generation || selected !== 'live' || document.hidden) {
        opened.getTracks().forEach(track => track.stop());
        if (request === generation) stopCamera('Preview stopped because this page is not visible. Select Start camera to continue.');
        return;
      }
      stream = opened;
      liveVideo.srcObject = opened;
      await liveVideo.play();
      if (request !== generation) return;
      pending = false;
      placeholder.hidden = true;
      badge.hidden = false;
      cameraSelect.disabled = false;
      startButton.firstChild.textContent = 'Camera connected ';
      const track = opened.getVideoTracks()[0];
      const settings = track.getSettings();
      resolution.textContent = settings.width && settings.height ? `${settings.width} × ${settings.height}` : 'Live';
      status('Camera live', 'Preview is active. Video stays in this browser; it is not recorded or uploaded.', true);
      track.addEventListener('ended', () => {
        if (stream === opened) stopCamera('The camera disconnected. Reconnect it and select Start camera.');
      });
      await refreshCameras();
    } catch (error) {
      if (opened) opened.getTracks().forEach(track => track.stop());
      if (request !== generation) return;
      stopCamera();
      const messages = {
        NotAllowedError: 'Camera permission was not granted. Allow camera access in your browser settings, then try again.',
        PermissionDeniedError: 'Camera permission was not granted. Allow camera access in your browser settings, then try again.',
        NotFoundError: 'No camera was found. Connect a camera to this device and try again.',
        DevicesNotFoundError: 'No camera was found. Connect a camera to this device and try again.',
        NotReadableError: 'The camera could not be opened. Close other apps using it and try again.',
        TrackStartError: 'The camera could not be opened. Close other apps using it and try again.',
        OverconstrainedError: 'The selected camera is unavailable. Choose Default camera and try again.',
        SecurityError: 'Your browser blocked camera access. Check its camera permissions and try again.'
      };
      status('Camera unavailable', messages[error.name] || 'The camera preview could not start. Check your camera connection and browser permissions, then try again.');
    }
  }

  function selectTab(name, updateAddress = false, focus = false) {
    if (!panels.some(panel => panel.id === name)) return;
    if (name !== selected) {
      if (name === 'live') recordedVideo.pause();
      else if (stream || pending) stopCamera('Preview stopped when you switched to Pre-recorded Video.');
    }
    selected = name;
    tabs.forEach(tab => {
      const active = tab.dataset.videoTab === name;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && focus) tab.focus();
    });
    panels.forEach(panel => { panel.hidden = panel.id !== name; });
    recordedSections.forEach(section => { section.hidden = name !== 'pre-recorded' || recordedVideo.dataset.source !== 'demo'; });
    if (updateAddress) history.replaceState(null, '', `#${name}`);
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab.dataset.videoTab, true));
    tab.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        selectTab(tabs[next].dataset.videoTab, true, true);
      }
    });
  });

  function selectFromHash() {
    const hash = location.hash;
    if (hash === '#live' || hash === '#pre-recorded') selectTab(hash.slice(1));
    else if (hash === '#evidence' || hash === '#video-stage' || hash === '#bag-placement-demo') selectTab('pre-recorded');
  }

  startButton.addEventListener('click', startCamera);
  stopButton.addEventListener('click', () => stopCamera());
  cameraSelect.addEventListener('change', () => {
    if (stream) { stopCamera(); startCamera(); }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && (stream || pending)) stopCamera('Preview stopped while the page was hidden. Select Start camera to continue.');
  });
  window.addEventListener('pagehide', () => stopCamera());
  recordedVideo.addEventListener('sigmoix:recorded-sourcechange', () => {
    recordedSections.forEach(section => { section.hidden = selected !== 'pre-recorded' || recordedVideo.dataset.source !== 'demo'; });
  });
  window.addEventListener('hashchange', selectFromHash);
  selectFromHash();
})();
