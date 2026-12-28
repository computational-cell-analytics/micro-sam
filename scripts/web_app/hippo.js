// The hippo of the loading animation eats points, boxes and scribbles in a random order.
(() => {
  const root = document.documentElement, loader = 'svg[viewBox="-1200 -1200 3000 3000"]';
  const foods = ["point", "box", "scribble"], nFoods = 600;
  let hippo = null, url = null;

  // The animations of the hippo have names instead of start times, for example 'yawn' or 'box-0'.
  function cook() {
    const seconds = Number(hippo.match(/data-seconds="(.*?)"/)[1]), starts = {bite: [], yawn: []};
    foods.forEach(food => [0, 1, 2].forEach(lane => starts[`${food}-${lane}`] = []));
    for (let i = 0; i < nFoods; i++) {
      const food = foods[Math.floor(Math.random() * foods.length)];
      starts[food === "box" ? "yawn" : "bite"].push(i * seconds);
      starts[`${food}-${i % 3}`].push((i - 1.5) * seconds);
    }
    return hippo.replace(/begin="(.*?)"/g, (_, name) => `begin="${starts[name].map(time => `${time}s`).join(";")}"`);
  }

  async function serve() {
    hippo ??= await (await fetch(getComputedStyle(root).getPropertyValue("--hippo").match(/url\("?(.*?)"?\)/)[1])).text();
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(new Blob([cook()], {type: "image/svg+xml"}));
    root.style.setProperty("--hippo", `url("${url}")`);
  }

  // The hippo gets a new menu while it is not visible.
  setInterval(() => document.querySelector(loader) || serve(), 3000);
})();
