// Send clicks and scribbles on the image to text boxes. The element '#brush' has the color and the text box of a scribble.
(() => {
  let stroke = null, overlay = null, count = 0;
  const getImage = () => document.querySelector("#image img");
  const getBrush = () => document.querySelector("#brush [data-color]")?.dataset;

  // The image keeps its aspect ratio inside of its element.
  function getGeometry() {
    const image = getImage(), rect = image.getBoundingClientRect();
    const scale = Math.min(rect.width / image.naturalWidth, rect.height / image.naturalHeight);
    const left = (rect.width - scale * image.naturalWidth) / 2, top = (rect.height - scale * image.naturalHeight) / 2;
    return {image, rect, scale, left, top};
  }

  // Get the pixel (x, y) under the mouse, or no pixel if the mouse is outside of the image.
  function getPoints(event) {
    const {image, rect, scale, left, top} = getGeometry();
    const x = (event.clientX - rect.left - left) / scale, y = (event.clientY - rect.top - top) / scale;
    if (x < 0 || y < 0 || x >= image.naturalWidth || y >= image.naturalHeight) return [];
    return [[Math.floor(x), Math.floor(y)]];
  }

  function clearOverlay() {
    const {image, rect} = getGeometry(), parent = image.parentElement;
    if (!overlay) {
      overlay = document.createElement("canvas");
      overlay.style.cssText = "position: absolute; pointer-events: none;";
    }
    parent.style.position = "relative";
    parent.appendChild(overlay);
    const origin = parent.getBoundingClientRect();
    overlay.style.left = `${rect.left - origin.left}px`;
    overlay.style.top = `${rect.top - origin.top}px`;
    overlay.width = rect.width;
    overlay.height = rect.height;
  }

  function drawStroke() {
    const {image, scale, left, top} = getGeometry(), context = overlay.getContext("2d");
    context.strokeStyle = stroke.color;
    context.lineWidth = scale * Math.max(3, Math.max(image.naturalWidth, image.naturalHeight) / 100);
    context.lineCap = context.lineJoin = "round";
    context.beginPath();
    stroke.points.forEach(([x, y]) => context.lineTo(left + scale * (x + 0.5), top + scale * (y + 0.5)));
    context.stroke();
  }

  function sendPoints(target, points) {
    if (!points.length) return;
    const box = document.querySelector(`#${target} textarea, #${target} input`);
    // The count makes each value unique, so that the same points can be sent again.
    const value = JSON.stringify({points, count: count++});
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(box), "value").set.call(box, value);
    box.dispatchEvent(new Event("input", {bubbles: true}));
  }

  document.addEventListener("pointerdown", event => {
    const brush = getBrush();
    if (event.button !== 0 || !brush?.color || event.target !== getImage()) return;
    event.preventDefault();
    stroke = {color: brush.color, target: brush.target, points: getPoints(event)};
    if (!overlay?.isConnected) clearOverlay();
  }, true);

  document.addEventListener("pointermove", event => {
    if (!stroke) return;
    stroke.points.push(...getPoints(event));
    drawStroke();
  }, true);

  document.addEventListener("pointerup", () => {
    if (stroke) sendPoints(stroke.target, stroke.points);
    // The new image shows the marked objects instead of the stroke. It does not change if there are none.
    if (stroke?.target === "object-stroke") clearOverlay();
    stroke = null;
  }, true);

  // A click with an active brush is a stroke. The click event of Gradio has a wrong position if the image is enlarged.
  document.addEventListener("click", event => {
    if (event.target === getImage() && !getBrush()?.color) sendPoints("click", getPoints(event));
  }, true);

  document.addEventListener("dragstart", event => event.target === getImage() && event.preventDefault(), true);

  // The new image shows the finished strokes, so the overlay only keeps the current one.
  document.addEventListener("load", event => {
    if (event.target !== getImage()) return;
    clearOverlay();
    if (stroke) drawStroke();
  }, true);
})();
