const cases = document.querySelector('.model-comparisons');
function pauseVideos() {
  for (const video of cases.querySelectorAll('video')) {
    video.pause();
  }
}
/* Videos play automatically (muted, looping) while they are on screen and pause when they leave it. */
const onScreen = new Set();
const videoVisibility = new IntersectionObserver(entries => {
  for (const {target: video, isIntersecting} of entries) {
    if (isIntersecting) {
      onScreen.add(video);
      if (!document.hidden) video.play().catch(() => {});
    } else {
      onScreen.delete(video);
      video.pause();
    }
  }
}, {rootMargin: '150px 0px'});

for (const item of window.MODEL_COMPARISON) {
  const row = document.createElement('article');
  row.className = 'comparison-row';
  const heading = document.createElement('h2');
  heading.className = 'model-case-title';
  heading.id = 'case-' + item.id;
  heading.textContent = item.title;
  row.setAttribute('aria-labelledby', heading.id);
  const description = document.createElement('p');
  description.className = 'model-case-description';
  description.textContent = item.description;
  const grid = document.createElement('div');
  grid.className = 'comparison-grid model-grid';
  row.append(heading, description, grid);
  cases.append(row);
  for (const card of item.cards) {
    const figure = document.createElement('figure');
    const caption = document.createElement('figcaption');
    caption.textContent = card.model;
    if (!card.reference && typeof card.success === 'boolean') {
      const outcome = document.createElement('span');
      outcome.className = 'model-outcome ' + (card.success ? 'success' : 'failure');
      outcome.textContent = card.success ? 'Success' : 'Failure';
      caption.append(outcome);
    }
    if (!card.path) {
      const placeholder = document.createElement('div');
      placeholder.className = 'model-pending';
      placeholder.textContent = 'Coming soon';
      figure.append(caption, placeholder);
      grid.append(figure);
      continue;
    }
    const video = document.createElement('video');
    video.controls = true;
    video.muted = true;
    video.playsInline = true;
    video.loop = true;
    video.preload = 'none';
    video.poster = card.path + '.poster.webp';
    video.setAttribute('aria-label', item.title + ' — ' + card.model);
    const format = video.canPlayType('video/mp4; codecs="avc1.640028"') ? '.mp4' : '.webm';
    video.src = card.path + format;
    let retried = false;
    video.addEventListener('error', () => {
      if (!retried) {
        retried = true;
        const resume = !video.paused;
        video.src = card.path + (format === '.mp4' ? '.webm' : '.mp4');
        video.load();
        if (resume) video.play().catch(() => {});
      } else {
        const link = document.createElement('a');
        link.className = 'media-error';
        link.href = card.path + '.mp4';
        link.textContent = 'Unable to play. Open video';
        figure.append(link);
      }
    });
    figure.append(caption, video);
    grid.append(figure);
    videoVisibility.observe(video);
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseVideos();
  else for (const video of onScreen) video.play().catch(() => {});
});
if (window.parent !== window) {
  const reportHeight = () => window.parent.postMessage({type: 'code2rsi-model-height', height: Math.ceil(document.querySelector('main').getBoundingClientRect().height)}, '*');
  new ResizeObserver(reportHeight).observe(document.querySelector('main'));
  window.addEventListener('message', event => {
    if (event.source === window.parent && event.data?.type === 'code2rsi-model-measure') reportHeight();
  });
}
