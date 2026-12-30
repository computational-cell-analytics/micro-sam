// Send clicks, scribbles and boxes on the image to text boxes. The element '#brush' has the color, the shape and the
// text box of a stroke. The points of a box are two opposite corners.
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

  // Get the pixel (x, y) under the mouse. Outside of the image, this is no pixel or the nearest one.
  function getPoints(event, useNearest = false) {
    const {image, rect, scale, left, top} = getGeometry(), width = image.naturalWidth, height = image.naturalHeight;
    const x = Math.floor((event.clientX - rect.left - left) / scale);
    const y = Math.floor((event.clientY - rect.top - top) / scale);
    if (useNearest) return [[Math.min(Math.max(x, 0), width - 1), Math.min(Math.max(y, 0), height - 1)]];
    return x < 0 || y < 0 || x >= width || y >= height ? [] : [[x, y]];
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

  // The image does not change after an error, so the app removes the stroke.
  window.clearStroke = clearOverlay;

  function drawStroke() {
    const {image, scale, left, top} = getGeometry(), context = overlay.getContext("2d");
    context.strokeStyle = stroke.color;
    context.lineWidth = scale * Math.max(3, Math.max(image.naturalWidth, image.naturalHeight) / 100);
    context.lineCap = context.lineJoin = "round";
    context.beginPath();
    stroke.points.forEach(([x, y]) => context.lineTo(left + scale * (x + 0.5), top + scale * (y + 0.5)));
    context.stroke();
  }

  function drawBox() {
    const {scale, left, top} = getGeometry(), context = overlay.getContext("2d");
    const [[x0, y0], [x1, y1]] = [stroke.points[0], stroke.points.at(-1)];
    context.clearRect(0, 0, overlay.width, overlay.height);
    // The light border makes the box visible on dark and bright images.
    for (const [color, width] of [["#fbf3e9", 5], [stroke.color, 2.5]]) {
      context.strokeStyle = color;
      context.lineWidth = width;
      context.strokeRect(left + scale * (x0 + 0.5), top + scale * (y0 + 0.5), scale * (x1 - x0), scale * (y1 - y0));
    }
  }

  const isSmall = points => [0, 1].some(i => Math.abs(points[0][i] - points.at(-1)[i]) < 3);

  const draw = () => stroke.isBox ? drawBox() : drawStroke();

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
    const points = getPoints(event), isBox = brush.shape === "box";
    if (isBox && !points.length) return;
    stroke = {color: brush.color, target: brush.target, points, isBox};
    if (!overlay?.isConnected) clearOverlay();
  }, true);

  document.addEventListener("pointermove", event => {
    if (!stroke) return;
    if (stroke.isBox) stroke.points = [stroke.points[0], ...getPoints(event, true)];
    else stroke.points.push(...getPoints(event));
    draw();
  }, true);

  document.addEventListener("pointerup", () => {
    if (stroke) sendPoints(stroke.target, stroke.points);
    // The new image shows the marked objects instead of the stroke. It does not change if there are none.
    if (stroke?.target === "object-stroke") clearOverlay();
    // The app ignores a box that is too small, so the image does not change.
    if (stroke?.isBox && isSmall(stroke.points)) clearOverlay();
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
    if (stroke?.points.length) draw();
  }, true);
})();
