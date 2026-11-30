// Split button: a main action + a caret that opens a menu of every action.
//
//   const sb = SplitButton.create({
//     actions: [{ id: "generate", label: "Generate" }, { id: "play", label: "Play" }, { id: "refetch", label: "Refetch" }],
//     getState: () => ({ primary: "play", busy: false,
//                        disabled: { refetch: "Generate the song first" } }),   // id -> reason (tooltip)
//     onSelect: (id) => { ... },
//   });
//   parent.appendChild(sb.el);   sb.refresh();  // call refresh() whenever the state may have changed
//
// The menu is one shared element on <body> (position: fixed), so list containers with
// overflow:hidden/auto can never clip it. Keyboard: Enter/Space/ArrowDown open, arrows move,
// Enter picks, Escape closes.
(() => {
  let menuEl = null;
  let openFor = null;          // the SplitButton instance whose menu is showing

  function ensureMenu() {
    if (menuEl) return menuEl;
    menuEl = document.createElement("div");
    menuEl.className = "split-menu hidden";
    menuEl.setAttribute("role", "menu");
    document.body.appendChild(menuEl);
    return menuEl;
  }

  function closeMenu() {
    if (!openFor) return;
    const inst = openFor;
    openFor = null;
    if (menuEl) menuEl.classList.add("hidden");
    inst.caret.setAttribute("aria-expanded", "false");
  }

  document.addEventListener("click", (e) => {
    if (!openFor) return;
    if (e.target.closest(".split-menu") || (openFor.el && openFor.el.contains(e.target))) return;
    closeMenu();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); }, true);
  window.addEventListener("resize", closeMenu);
  document.addEventListener("scroll", closeMenu, true);

  function create(options) {
    const actions = options.actions;
    const inst = { options, el: document.createElement("div") };
    inst.el.className = "split-btn";

    inst.main = document.createElement("button");
    inst.main.type = "button";
    inst.main.className = "split-main";

    inst.caret = document.createElement("button");
    inst.caret.type = "button";
    inst.caret.className = "split-caret";
    inst.caret.setAttribute("aria-haspopup", "menu");
    inst.caret.setAttribute("aria-expanded", "false");
    inst.caret.setAttribute("aria-label", "More actions");
    inst.caret.innerHTML = '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M1 3l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

    inst.el.append(inst.main, inst.caret);
    inst.state = { primary: actions[0].id, busy: false, disabled: {} };

    const label = (id) => (actions.find((a) => a.id === id) || actions[0]).label;
    const reasonFor = (id) => (inst.state.busy && !(inst.state.allowWhileBusy || []).includes(id))
      ? (inst.state.busyReason || "Working...")
      : (inst.state.disabled || {})[id];

    inst.refresh = () => {
      inst.state = { primary: actions[0].id, busy: false, disabled: {}, ...(options.getState ? options.getState() : {}) };
      const primary = inst.state.primary;
      const reason = reasonFor(primary);
      inst.main.textContent = inst.state.busy ? (inst.state.busyLabel || "Working...") : label(primary);
      inst.main.disabled = !!reason;
      inst.main.title = reason || "";
      inst.el.dataset.primary = primary;
      inst.el.classList.toggle("is-busy", !!inst.state.busy);
      inst.el.classList.toggle("is-hot", !!inst.state.hot);          // e.g. a karaoke version was found
      // the caret stays usable unless every action is unavailable
      inst.caret.disabled = actions.every((a) => !!reasonFor(a.id));
      if (openFor === inst) renderMenu(inst);
    };

    inst.main.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!inst.main.disabled) options.onSelect(inst.state.primary);
    });
    inst.caret.addEventListener("click", (e) => {
      e.stopPropagation();
      if (openFor === inst) return closeMenu();
      closeMenu();
      inst.refresh();
      openMenu(inst);
    });
    inst.caret.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); if (openFor !== inst) { inst.refresh(); openMenu(inst); } focusItem(0); }
    });

    inst.refresh();
    return inst;
  }

  function renderMenu(inst) {
    const menu = ensureMenu();
    menu.innerHTML = "";
    inst.options.actions.forEach((a) => {
      const reason = (inst.state.busy && !(inst.state.allowWhileBusy || []).includes(a.id))
        ? (inst.state.busyReason || "Working...") : (inst.state.disabled || {})[a.id];
      const item = document.createElement("button");
      item.type = "button";
      item.className = "split-item" + (a.id === inst.state.primary ? " is-default" : "");
      item.setAttribute("role", "menuitem");
      item.dataset.action = a.id;
      item.disabled = !!reason;
      item.title = reason || a.hint || "";
      item.innerHTML = `<span class="split-item-label"></span><span class="split-item-hint"></span>`;
      item.querySelector(".split-item-label").textContent = a.label;
      item.querySelector(".split-item-hint").textContent = reason || a.hint || "";
      item.addEventListener("click", (e) => {
        e.stopPropagation();
        if (item.disabled) return;
        closeMenu();
        inst.options.onSelect(a.id);
      });
      item.addEventListener("keydown", (e) => {
        const items = Array.from(menu.querySelectorAll(".split-item:not(:disabled)"));
        const i = items.indexOf(item);
        if (e.key === "ArrowDown") { e.preventDefault(); (items[i + 1] || items[0]).focus(); }
        else if (e.key === "ArrowUp") { e.preventDefault(); (items[i - 1] || items[items.length - 1]).focus(); }
        else if (e.key === "Tab") closeMenu();
      });
      menu.appendChild(item);
    });
  }

  function focusItem(i) {
    const items = menuEl ? Array.from(menuEl.querySelectorAll(".split-item:not(:disabled)")) : [];
    if (items[i]) items[i].focus();
  }

  function openMenu(inst) {
    const menu = ensureMenu();
    renderMenu(inst);
    openFor = inst;
    inst.caret.setAttribute("aria-expanded", "true");
    menu.classList.remove("hidden");
    const r = inst.el.getBoundingClientRect();
    const mw = Math.max(r.width, 210);
    menu.style.minWidth = `${mw}px`;
    const mh = menu.offsetHeight;
    const left = Math.min(Math.max(8, r.right - mw), window.innerWidth - mw - 8);
    const below = r.bottom + 4 + mh <= window.innerHeight - 8;
    menu.style.left = `${left}px`;
    menu.style.top = `${below ? r.bottom + 4 : Math.max(8, r.top - mh - 4)}px`;
  }

  window.SplitButton = { create, closeMenu };
})();
