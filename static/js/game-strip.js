/* GIF pairs; load only static first frames until a pair is hovered. */
(() => {
  const strip = document.querySelector('.game-strip');
  if (!strip) return;
  const track = strip.querySelector('.game-strip-track');
  const images = [...track.querySelectorAll('img')];
  images.forEach(image => { image.dataset.poster = image.getAttribute('src'); });
  const loads = new WeakMap();
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let inView = false, highlighted = null, paused = false;
  let frame = 0, last = 0, offset = 0, width = strip.clientWidth / 2;

  function tick(now) {
    if (last) offset += Math.min(now - last, 100) * .035;
    last = now;
    if (width && offset >= width) {
      offset -= width;
      track.append(track.firstElementChild);
    }
    track.style.transform = `translate3d(${-offset}px, 0, 0)`;
    frame = requestAnimationFrame(tick);
  }

  function update() {
    const active = inView && !document.hidden ? highlighted : null;
    for (const image of images) {
      if (!active?.contains(image) && image.getAttribute('src') !== image.dataset.poster) image.src = image.dataset.poster;
    }
    if (active) {
      if (!loads.has(active)) {
        active.classList.add('is-loading');
        loads.set(active, Promise.all([...active.querySelectorAll('img')].map(image => new Promise((resolve, reject) => {
          const preload = new Image();
          preload.onload = resolve;
          preload.onerror = reject;
          preload.src = image.dataset.gif;
        }))));
      }
      loads.get(active).then(() => {
        active.classList.remove('is-loading');
        if (highlighted !== active || !inView || document.hidden) return;
        for (const image of active.querySelectorAll('img')) {
          if (image.getAttribute('src') !== image.dataset.gif) image.src = image.dataset.gif;
        }
      }).catch(() => {
        active.classList.remove('is-loading');
        loads.delete(active);
      });
    }
    if (inView && !document.hidden && !highlighted && !paused && !reducedMotion.matches) {
      if (!frame) frame = requestAnimationFrame(tick);
    } else {
      cancelAnimationFrame(frame);
      frame = last = 0;
    }
  }

  function highlight(pair) {
    highlighted?.classList.remove('is-highlighted');
    highlighted = pair;
    if (pair) {
      const left = strip.getBoundingClientRect().left;
      const pairLeft = track.getBoundingClientRect().left + pair.offsetLeft;
      const enlargedLeft = pairLeft - width / 4;
      const enlargedRight = pairLeft + width * 1.25;
      const shift = Math.max(0, left - enlargedLeft) - Math.max(0, enlargedRight - left - strip.clientWidth);
      pair.style.setProperty('--highlight-shift', `${shift}px`);
      pair.classList.add('is-highlighted');
    }
    update();
  }

  for (const pair of track.children) {
    pair.addEventListener('pointerenter', event => {
      if (event.pointerType !== 'touch') highlight(pair);
    });
    pair.addEventListener('pointerleave', event => {
      if (event.pointerType !== 'touch' && highlighted === pair) highlight(null);
    });
    pair.addEventListener('pointerup', event => {
      if (event.pointerType === 'touch') highlight(highlighted === pair ? null : pair);
    });
  }
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    update();
  }).observe(strip);
  new ResizeObserver(() => {
    const nextWidth = strip.clientWidth / 2;
    offset = width ? offset * nextWidth / width : 0;
    width = nextWidth;
    track.style.transform = `translate3d(${-offset}px, 0, 0)`;
    if (highlighted) highlight(highlighted);
  }).observe(strip);
  strip.addEventListener('keydown', event => {
    if (![' ', 'ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === ' ') paused = !paused;
    else {
      highlight(null);
      if (event.key === 'ArrowRight') track.append(track.firstElementChild);
      else track.prepend(track.lastElementChild);
      offset = strip.scrollLeft = 0;
      track.style.transform = 'translate3d(0, 0, 0)';
    }
    update();
  });
  document.addEventListener('visibilitychange', update);
  reducedMotion.addEventListener('change', update);
})();
