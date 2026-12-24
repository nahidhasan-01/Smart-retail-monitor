# Live and pre-recorded video workspace

The existing private Sigmoix website now has separate Live Video and Pre-recorded Video tabs. The current corrected Test.mp4 demo belongs to Pre-recorded Video and remains the initial view, with its original detections, confidence filters, evaluation, scenario guide and downloads.

Live Video supports a browser camera preview through Start camera, camera selection and Stop preview. Camera access is requested only after a button click. Audio is disabled; preview frames stay in the browser and are not uploaded or recorded. Live AI analysis is explicitly marked Not connected. No prerecorded boxes or accuracy figures are overlaid on camera footage.

The camera is released when the user stops, switches to the recorded section, leaves the page or hides the page. A delayed permission result is released if the user has already left Live Video. Permission denial, missing/unavailable devices and camera disconnection have actionable messages. A camera-equipped device and browser permission are required for an actual preview.

Keyboard navigation supports arrow keys, Home and End, with tab/panel ARIA relationships. `#live` and `#pre-recorded` select sections; the evidence link restores the recorded section. Camera startup is never automatic through a URL.

Validation is recorded in `outputs/site_video_sections_v1/browser-qa.json`. Eleven browser behavior checks passed, with zero runtime exceptions. Camera tests used Chromium's synthetic camera, not a physical camera. Layout checks passed for both sections at390px and320px, and desktop/mobile screenshots were reviewed. Existing recorded media/data files are byte-for-byte unchanged from the corrected demonstration. Tests verified the actual product box still appears at four seconds.

Site source changes are limited to index.html, styles.css, video-sections.js and README.md. No ML weights, training data or evaluation scores changed. Publication metadata is recorded separately in the output directory.
