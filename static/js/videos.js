/* Case videos generated from VIDEO_PATHS.md. */
/* Videos play automatically (muted) while they are on screen and pause when they leave it. */
const videoVisibility = new IntersectionObserver(entries => {
  for (const {target: video, isIntersecting} of entries) {
    if (isIntersecting) video.play().catch(() => {});
    else video.pause();
  }
}, {rootMargin: '150px 0px'});
for (const video of document.querySelectorAll('video:not([data-playback="manual"])')) {
  video.muted = true;
  videoVisibility.observe(video);
}

for (const browser of document.querySelectorAll('.video-browser')) {
  const rows = (window.CODE2RSI_VIDEOS || {})[browser.dataset.task] || [];
  if (!rows.length) {
    browser.textContent = 'Videos coming soon.';
    continue;
  }
  let caseId = rows[0].case;

  function buttons(label, choices, selected, onSelect) {
    const group = document.createElement('div');
    group.className = 'video-selector';
    const heading = document.createElement('span');
    heading.className = 'selector-label';
    heading.textContent = label;
    const controls = document.createElement('div');
    controls.className = 'selector-buttons';
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', label);
    for (const [value, text] of choices) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = text;
      button.dataset.value = value;
      button.setAttribute('aria-pressed', String(value === selected));
      button.addEventListener('click', () => {
        if (value === selected) return;
        onSelect(value);
        render();
        const updatedGroup = [...browser.querySelectorAll('[role="group"]')]
          .find(element => element.getAttribute('aria-label') === label);
        [...updatedGroup.querySelectorAll('button')].find(element => element.dataset.value === value)?.focus({preventScroll: true});
      });
      controls.append(button);
    }
    group.append(heading, controls);
    return group;
  }

  function render() {
    for (const video of browser.querySelectorAll('video')) {
      videoVisibility.unobserve(video);
      video.pause();
      video.removeAttribute('src');
      video.replaceChildren();
      video.load();
    }
    browser.replaceChildren();
    const cases = rows;
    if (!cases.some(row => row.case === caseId)) caseId = cases[0].case;
    const sideBySide = ['text-scene', 'minecraft'].includes(browser.dataset.task);
    const layout = sideBySide ? document.createElement('div') : browser;
    if (sideBySide) {
      layout.className = 'case-comparison';
      browser.append(layout);
    } else {
      browser.append(buttons('Case', cases.map(item => [item.case, item.case_label]), caseId, value => { caseId = value; }));
    }
    for (const row of sideBySide ? cases : cases.filter(item => item.case === caseId)) {
      const group = sideBySide ? document.createElement('section') : layout;
      if (sideBySide) {
        group.className = 'case-group';
        const heading = document.createElement('h4');
        heading.textContent = row.case_label;
        group.append(heading);
        layout.append(group);
      }
      const grid = document.createElement('div');
      grid.className = 'video-grid';
      const referenceTitle = browser.dataset.task === 'robot' ? 'Reference policy' : 'Reference video';
      const panels = [['baseline', 'Harness only'], ['generated', 'Code2RSI']];
      if (!['text-scene', 'minecraft'].includes(browser.dataset.task)) panels.unshift(['reference', referenceTitle]);
      if (panels.length === 2) grid.classList.add('two-videos');
      for (const [key, title] of panels) {
        const card = document.createElement('figure');
        card.className = 'video-card' + (key === 'generated' ? ' generated' : '');
        const caption = document.createElement('figcaption');
        caption.textContent = title + (row[key + '_note'] ? ` (${row[key + '_note']})` : '');
        const frame = document.createElement('div');
        frame.className = 'video-frame';
        const message = document.createElement('p');
        message.className = 'video-empty';
        if (row[key]) {
          const video = document.createElement('video');
          video.controls = true;
          video.playsInline = true;
          video.muted = true;
          video.loop = true;
          video.preload = 'none';
          if (row[key + '_poster']) video.poster = row[key + '_poster'];
          video.setAttribute('aria-label', `${title}: ${row.case_label}`);
          const paths = [row[key], row[key + '_fallback']].filter(Boolean);
          const supported = paths.filter(path => video.canPlayType(path.endsWith('.webm')
            ? 'video/webm; codecs="vp9"' : 'video/mp4; codecs="avc1.42E01E"'));
          const candidates = supported.length ? supported : paths;
          let candidate = 0;
          let playRequested = false;
          video.addEventListener('play', () => { playRequested = true; });
          video.src = candidates[candidate];
          video.addEventListener('error', () => {
            if (!video.isConnected || !video.getAttribute('src')) return;
            if (++candidate < candidates.length) {
              video.src = candidates[candidate];
              if (playRequested) video.play().catch(() => {});
              return;
            }
            video.hidden = true;
            message.textContent = 'Video unavailable.';
            const link = document.createElement('a');
            link.href = paths[0];
            link.textContent = ' Open video';
            link.target = '_blank';
            link.rel = 'noopener';
            message.append(link);
            frame.append(message);
          });
          frame.append(video);
          videoVisibility.observe(video);
        } else {
          message.textContent = row[key + '_status'] === 'failed' ? 'Execution failed — no video generated' : 'Video coming soon';
          frame.append(message);
        }
        card.append(caption, frame);
        grid.append(card);
      }
      group.append(grid);
    }
  }
  render();
}
