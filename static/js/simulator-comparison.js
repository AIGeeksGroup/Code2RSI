for (const row of document.querySelectorAll('.comparison-row')) {
  const videos = [...row.querySelectorAll('video')];
  const controls = row.querySelector('.comparison-controls');
  const status = document.createElement('p');
  status.className = 'comparison-status';
  status.setAttribute('role', 'status');
  status.hidden = true;
  row.append(status);
  controls.hidden = false;
  const playButton = controls.querySelector('[data-action="play"]');
  let actionId = 0;
  controls.addEventListener('click', async event => {
    const action = event.target.closest('button')?.dataset.action;
    if (!action) return;
    const currentAction = ++actionId;
    status.hidden = true;
    if (action === 'play') {
      playButton.textContent = 'Loading…';
      playButton.disabled = true;
      const results = await Promise.allSettled(videos.map(video => video.play()));
      if (currentAction !== actionId) return;
      playButton.textContent = 'Play together';
      playButton.disabled = false;
      if (results.some(result => result.status === 'rejected' && result.reason?.name !== 'AbortError')) {
        status.textContent = 'A video could not start. Try its individual play control.';
        status.hidden = false;
      }
    } else {
      playButton.textContent = 'Play together';
      playButton.disabled = false;
      for (const video of videos) {
        video.pause();
        if (action === 'reset' && video.readyState > 0) video.currentTime = 0;
      }
    }
  });
  /* The row plays automatically (muted) while it is on screen, restarts together when every clip has ended,
     and pauses when it leaves the screen. The buttons above still work. */
  const playRow = () => { for (const video of videos) video.play().catch(() => {}); };
  let rowVisible = false;
  new IntersectionObserver(entries => {
    const visible = entries[entries.length - 1].isIntersecting;
    if (visible === rowVisible) return;
    rowVisible = visible;
    if (visible) playRow();
    else for (const video of videos) video.pause();
  }, {rootMargin: '150px 0px'}).observe(videos[0].closest('.comparison-grid') || row);
  for (const video of videos) {
    video.muted = true;
    video.addEventListener('ended', () => {
      if (!rowVisible || !videos.every(item => item.ended)) return;
      for (const item of videos) item.currentTime = 0;
      playRow();
    });
  }
  for (const video of videos) {
    if (!video.canPlayType('video/mp4; codecs="avc1.42E01E"')) {
      video.src = video.getAttribute('src').replace(/(?:\.faststart)?\.mp4$/, '.webm');
    }
    video.addEventListener('error', () => {
      status.textContent = 'A video could not load. Please reload the page or try another browser.';
      status.hidden = false;
    });
  }
}
if (window.parent !== window) {
  const content = document.querySelector('main');
  const reportHeight = () => window.parent.postMessage({
    type: 'code2rsi-simulator-height', height: Math.ceil(content.getBoundingClientRect().height)
  }, '*');
  new ResizeObserver(reportHeight).observe(content);
  window.addEventListener('message', event => {
    if (event.source === window.parent && event.data?.type === 'code2rsi-simulator-measure') reportHeight();
  });
}
