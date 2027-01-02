(function () {
  const $ = (id) => document.getElementById(id);
  const all = (selector, parent = document) => Array.from(parent.querySelectorAll(selector));
  const root = document.body.dataset.root;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* Switch between the guide and the playground of a chapter, and remember the choice. */
  const views = {};
  all("[data-view-for]").forEach((box) => {
    const key = box.dataset.viewFor;
    const play = $("play-" + key), guide = $("guide-" + key), head = box.closest(".head");
    const buttons = all("[data-view]", box), toggle = box.querySelector(".hs-switch");
    let current = "guide";
    function set(view, store) {
      const playing = view === "play";
      current = view;
      buttons.forEach((button) => button.setAttribute("aria-pressed", button.dataset.view === view));
      toggle.setAttribute("aria-checked", playing);
      head.classList.toggle("playing", playing);
      play.closest(".chap").classList.toggle("play-on", playing);
      play.hidden = !playing;
      guide.hidden = playing;
      if (store) try { localStorage.setItem("musam-view-" + key, view); } catch (error) { /* The storage is optional. */ }
    }
    function choose(view) {
      set(view, true);
      (view === "play" ? play : guide).scrollIntoView({behavior: "instant", block: "start"});
    }
    buttons.forEach((button) => button.addEventListener("click", () => choose(button.dataset.view)));
    toggle.addEventListener("click", () => choose(current === "play" ? "guide" : "play"));
    box.addEventListener("pointermove", (event) => {
      const rect = toggle.getBoundingClientRect();
      toggle.style.setProperty("--hx", Math.round((event.clientX - rect.left) / rect.width * 100) + "%");
    });
    let saved = null;
    try { saved = localStorage.getItem("musam-view-" + key); } catch (error) { /* The storage is optional. */ }
    set(saved === "play" ? "play" : "guide", false);
    views[key] = {set, play, guide};
  });

  /* Make the target of a link visible, if a view or a closed question hides it. */
  function reveal(id) {
    const target = $(id);
    if (!target) return null;
    Object.values(views).forEach((view) => {
      if (view.guide.hidden && view.guide.contains(target)) view.set("guide", true);
      if (view.play.hidden && view.play.contains(target)) view.set("play", true);
    });
    const question = target.closest("details");
    if (question) question.open = true;
    return target;
  }

  /* Fill the list of sections in each chapter. */
  const tocLinks = {};
  all(".chap").forEach((chapter) => {
    const toc = chapter.querySelector(".toc");
    if (!toc.childElementCount) {
      const title = document.createElement("span");
      title.className = "toc-h";
      title.textContent = "In this chapter";
      toc.append(title);
      const items = all(".row[id]", chapter).map((row) => [row.id, row.querySelector("h3").textContent]);
      const play = chapter.querySelector("[id^=play-]");
      if (play) items.push([play.id, "Playground"]);
      items.forEach(([id, text]) => {
        const link = document.createElement("a");
        link.href = "#" + id;
        link.textContent = text;
        toc.append(link);
      });
      toc.hidden = items.length === 0;
    }
    all('a[href^="#"]', toc).forEach((link) => { tocLinks[link.getAttribute("href").slice(1)] = link; });
  });
  const tocObserver = new IntersectionObserver((entries) => entries.forEach((entry) => {
    const link = tocLinks[entry.target.id];
    if (!entry.isIntersecting || !link) return;
    const toc = link.closest(".toc");
    all("a[aria-current]", toc).forEach((other) => other.removeAttribute("aria-current"));
    link.setAttribute("aria-current", "true");
    const bounds = toc.getBoundingClientRect(), rect = link.getBoundingClientRect();
    if (rect.top < bounds.top || rect.bottom > bounds.bottom) toc.scrollTop += rect.top - bounds.top - bounds.height / 2;
  }), {rootMargin: "-15% 0px -70% 0px"});
  Object.keys(tocLinks).forEach((id) => { if ($(id)) tocObserver.observe($(id)); });

  /* The menu for small screens. */
  const nav = document.querySelector(".nav"), menuButton = $("menubtn");
  function setMenu(open) {
    nav.classList.toggle("open", open);
    menuButton.setAttribute("aria-expanded", open);
  }
  menuButton.addEventListener("click", () => setMenu(!nav.classList.contains("open")));

  /* Images that load late move the content. Keep the target of a jump in place until the user does something. */
  let jumpTarget = null, jumpTimer = 0, jumpTop = null;
  function keepInPlace() {
    if (!jumpTarget) return;
    if (jumpTop === null) jumpTarget.scrollIntoView({behavior: "instant", block: "start"});
    else scrollBy({behavior: "instant", top: jumpTarget.getBoundingClientRect().top - jumpTop});
  }
  function endJump() {
    jumpTarget = null;
    clearInterval(jumpTimer);
  }
  function startJump(target, delay, top = null) {
    endJump();
    jumpTop = top;
    jumpTimer = setTimeout(() => {
      jumpTarget = target;
      keepInPlace();
      const timer = jumpTimer = setInterval(keepInPlace, 100);
      setTimeout(() => clearInterval(timer), 1500);
    }, delay);
  }
  ["wheel", "touchstart", "pointerdown", "keydown"].forEach((name) => addEventListener(name, endJump, {passive: true}));
  document.addEventListener("load", (event) => { if (event.target.tagName === "IMG") keepInPlace(); }, true);

  /* Links in the page. */
  function goTo(id, behavior) {
    const target = reveal(id);
    if (!target) return false;
    const isFar = Math.abs(target.getBoundingClientRect().top) > innerHeight * 1.5;
    const mode = behavior || (reduceMotion || isFar ? "instant" : "smooth");
    target.scrollIntoView({behavior: mode, block: "start"});
    startJump(target, mode === "instant" ? 0 : 900);
    return true;
  }
  document.addEventListener("click", (event) => {
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    const id = decodeURIComponent(link.getAttribute("href").slice(1));
    if (link.dataset.cls) $(link.dataset.cls === "pix" ? "sw-pix" : "sw-obj").click();
    if (!id || !goTo(id)) return;
    event.preventDefault();
    setMenu(false);
    history.pushState(null, "", "#" + id);
  });
  function goToHash() {
    if (location.hash.length > 1) goTo(decodeURIComponent(location.hash.slice(1)), "instant");
  }
  addEventListener("popstate", goToHash);

  /* A reload keeps the visible section in place. */
  addEventListener("pagehide", () => {
    const tops = all("main > section[id], .row[id]").filter((node) => node.getClientRects().length)
      .map((node) => [node.id, node.getBoundingClientRect().top]);
    sessionStorage.setItem("position", JSON.stringify(tops.filter(([, top]) => top < innerHeight / 2).pop() || null));
  });
  addEventListener("load", () => setTimeout(() => {
    const isReload = performance.getEntriesByType("navigation")[0]?.type === "reload";
    const [id, top] = (isReload && JSON.parse(sessionStorage.getItem("position"))) || [];
    const target = id && reveal(id);
    if (target) startJump(target, 0, top);
    else goToHash();
  }, 60));

  /* Copy buttons. Commands are copied without comments and without the prompt sign. */
  all("[data-copy]").forEach((button) => button.addEventListener("click", () => {
    const pre = button.closest(".term").querySelector("pre"), label = button.dataset.label || button.textContent;
    button.dataset.label = label;
    let text = pre.innerText;
    if (!button.closest(".python")) {
      text = text.split("\n").filter((line) => line.trim() && !line.trim().startsWith("#")).join("\n").replace(/^\$ /gm, "");
    }
    function show(message, time) {
      button.textContent = message;
      setTimeout(() => { button.textContent = label; }, time);
    }
    function select() {
      getSelection().selectAllChildren(pre);
      show("Selected, now copy", 2600);
    }
    try { navigator.clipboard.writeText(text.trimEnd()).then(() => show("Copied", 1600), select); } catch (error) { select(); }
  }));

  /* Enlarge images. */
  const zoom = $("zoom");
  all(".zoomable").forEach((button) => button.addEventListener("click", () => {
    const image = button.querySelector("img");
    $("zoom-img").src = image.src;
    $("zoom-img").alt = image.alt;
    zoom.showModal();
  }));
  $("zoom-close").addEventListener("click", () => zoom.close());
  zoom.addEventListener("click", (event) => { if (event.target === zoom) zoom.close(); });

  /* Open or close all questions of a section. */
  all(".doc").forEach((section) => {
    const questions = all(":scope > .question", section);
    if (!questions.length) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "linkbtn openall";
    button.textContent = "Open all answers";
    button.addEventListener("click", () => {
      const open = questions.some((question) => !question.open);
      questions.forEach((question) => { question.open = open; });
      button.textContent = open ? "Close all answers" : "Open all answers";
    });
    section.prepend(button);
  });

  /* Search. The browser loads the index of pdoc when the search opens for the first time. */
  const search = $("search"), input = $("search-input"), info = $("search-info"), results = $("search-results");
  let index = null;
  function loadIndex() {
    index = index || new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = root + "search.js";
      script.onload = () => resolve(window.pdocSearch);
      script.onerror = reject;
      document.head.append(script);
    });
    return index;
  }
  function getExcerpt(html, term) {
    const text = new DOMParser().parseFromString(html || "", "text/html").body.textContent.replace(/\s+/g, " ").trim();
    const position = text.toLowerCase().indexOf(term.toLowerCase().split(" ")[0]);
    const start = position > 90 ? text.lastIndexOf(" ", position - 60) + 1 : 0;
    return (start ? "... " : "") + text.slice(start, start + 220);
  }
  function addText(parent, tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;
    parent.append(element);
  }
  async function runSearch() {
    const term = input.value.trim();
    if (!term) {
      results.replaceChildren();
      info.textContent = "Search the guide, the FAQ and the API reference.";
      return;
    }
    info.textContent = "The search index loads.";
    let found;
    try { found = (await loadIndex())(term); } catch (error) {
      info.textContent = "The search index is not available. Load the page again.";
      return;
    }
    if (term !== input.value.trim()) return;
    const isGuide = ({doc}) => doc.kind === "guide";
    found = [...found.filter(isGuide), ...found.filter((result) => !isGuide(result))];
    info.textContent = found.length === 1 ? "1 result" : found.length + " results" + (found.length > 50 ? ", the first 50 are shown" : "");
    results.replaceChildren(...found.slice(0, 50).map(({doc}) => {
      const item = document.createElement("li"), link = document.createElement("a");
      const page = root + doc.modulename.replaceAll(".", "/") + ".html";
      link.href = (doc.kind === "guide" && $("about") ? "" : page) + (doc.qualname ? "#" + doc.qualname : "");
      addText(link, "small", doc.kind === "guide" ? "Documentation" : "API, " + doc.kind);
      addText(link, "b", doc.title || doc.fullname);
      addText(link, "span", getExcerpt(doc.doc, term));
      item.append(link);
      return item;
    }));
  }
  function openSearch(term) {
    if (term) input.value = term;
    if (!search.open) search.showModal();
    input.select();
    runSearch();
  }
  $("searchbtn").addEventListener("click", () => openSearch());
  let timer = 0;
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(runSearch, 120); });
  results.addEventListener("click", (event) => { if (event.target.closest("a")) search.close(); });
  search.addEventListener("click", (event) => { if (event.target === search) search.close(); });
  search.addEventListener("keydown", (event) => {
    const links = all("a", results), position = links.indexOf(document.activeElement);
    if (event.key === "Enter" && event.target === input && links.length) links[0].click();
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const next = position + (event.key === "ArrowDown" ? 1 : -1);
    (next < 0 ? input : links[Math.min(next, links.length - 1)] || input).focus();
  });
  document.addEventListener("keydown", (event) => {
    const isTyping = /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) && !/^(radio|checkbox|range)$/.test(event.target.type);
    const isShortcut = (event.key === "/" && !isTyping) || (event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey));
    if (!isShortcut) return;
    event.preventDefault();
    openSearch();
  });
  const initialTerm = new URL(location).searchParams.get("search");
  if (initialTerm) openSearch(initialTerm);

  /* Get a function that moves the mouth of a hippo: 0 is the closed mouth and 1 is the open mouth. */
  function getMouth(node) {
    const number = /-?[\d.]+/g;
    const parts = all("[data-open]", node).map((part) => {
      const open = part.dataset.open, name = open.startsWith("translate") ? "transform" : "d", closed = part.getAttribute(name);
      return {part, name, closed, from: closed.match(number).map(Number), to: open.match(number).map(Number)};
    });
    return (t) => parts.forEach(({part, name, closed, from, to}) => {
      let i = 0;
      part.setAttribute(name, closed.replace(number, () => (from[i] + (to[i] - from[i++]) * t).toFixed(1)));
    });
  }
  window.getMouth = getMouth;

  /* The hippo moves along the navigation and marks the current chapter. */
  const track = $("hippotrack"), hippo = $("navhippo"), links = all(".nav a.link");
  const ids = links.map((link) => link.dataset.nav);
  const pellets = links.map(() => track.insertBefore(Object.assign(document.createElement("i"), {className: "pel"}), hippo));
  const setMouth = getMouth(hippo), biteTime = 380;
  let positions = [], current = 0, chewEnd = 0, chewStart = 0;
  function layout() {
    const bounds = nav.getBoundingClientRect(), isWide = innerWidth > 1180;
    positions = links.map((link, i) => {
      const rect = link.getBoundingClientRect();
      return isWide ? rect.left + rect.width / 2 - bounds.left : 28 + i * (bounds.width - 56) / (links.length - 1);
    });
    pellets.forEach((pellet, i) => { pellet.style.left = positions[i] + "px"; });
    hippo.style.left = positions[current] + "px";
  }
  /* Chew with full bites for about this time. */
  function chew(duration) {
    const now = performance.now(), isChewing = now < chewEnd;
    if (!isChewing) chewStart = now;
    chewEnd = chewStart + Math.ceil((now + duration - chewStart) / biteTime) * biteTime;
    if (isChewing) return;
    requestAnimationFrame(function step(time) {
      const isDone = time >= chewEnd;
      setMouth(isDone ? 0 : (1 - Math.cos((time - chewStart) / biteTime * 2 * Math.PI)) / 2);
      if (!isDone) requestAnimationFrame(step);
    });
  }
  function moveHippo(id, animate = true) {
    const next = ids.indexOf(id), previous = current;
    if (next < 0) return;
    const distance = Math.abs(positions[next] - positions[previous]) || 1;
    const duration = animate && next !== previous ? Math.min(1500, 500 + Math.abs(next - previous) * 260) : 0;
    hippo.classList.toggle("left", next < previous);
    hippo.style.transitionDuration = duration + "ms";
    if (duration && !reduceMotion) chew(duration);
    pellets.forEach((pellet, i) => {
      const isOnPath = i > previous && i <= next;
      const delay = isOnPath ? Math.abs(positions[i] - positions[previous]) / distance * duration * .92 : 0;
      pellet.style.transitionDelay = Math.round(delay) + "ms";
      pellet.classList.toggle("eaten", i <= next);
    });
    current = next;
    hippo.style.left = positions[next] + "px";
  }
  function markChapter(id, animate) {
    links.forEach((link) => {
      if (link.dataset.nav === id) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
    moveHippo(id, animate);
  }
  layout();
  addEventListener("resize", layout);
  const sections = all("main > section[data-nav]");
  if (sections.length) markChapter(sections[0].dataset.nav, false);
  const chapterObserver = new IntersectionObserver((entries) => entries.forEach((entry) => {
    if (entry.isIntersecting) markChapter(entry.target.dataset.nav);
  }), {rootMargin: "-45% 0px -50% 0px"});
  sections.forEach((section) => chapterObserver.observe(section));
})();
