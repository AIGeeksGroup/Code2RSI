// Fit embedded comparison pages to their content, including on file://.
for (const name of ['simulator', 'model']) {
  const frame = document.querySelector(`.${name}-frame`);
  if (!frame) continue;
  window.addEventListener('message', event => {
    if (event.source !== frame.contentWindow || event.data?.type !== `code2rsi-${name}-height`) return;
    const height = event.data.height;
    if (Number.isFinite(height) && height > 0) frame.style.height = `${Math.ceil(height)}px`;
  });
  frame.addEventListener('load', () => {
    frame.contentWindow.postMessage({ type: `code2rsi-${name}-measure` }, '*');
  });
}
