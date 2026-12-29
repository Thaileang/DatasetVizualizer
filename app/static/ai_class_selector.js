const CLASSES_STORAGE_KEY = "datasetviz.ai_classes_v2";

export const AI_CLASSES = [
  "person",
  "wheelchair",
  "fallen_person",
  "white_cane",
  "cane",
  "crutches",
  "walker",
  "stroller",
  "guide_dog",
  "umbrella",
];

function loadSelectedClasses() {
  try {
    const raw = JSON.parse(window.localStorage.getItem(CLASSES_STORAGE_KEY) || "null");
    if (Array.isArray(raw)) {
      const valid = raw.filter((c) => AI_CLASSES.includes(c));
      if (valid.length) return new Set(valid);
    }
  } catch {
    // Ignore storage errors
  }
  return new Set(AI_CLASSES);
}

function saveSelectedClasses(selectedSet) {
  try {
    window.localStorage.setItem(CLASSES_STORAGE_KEY, JSON.stringify(Array.from(selectedSet)));
  } catch {
    // Ignore storage errors
  }
}

export function createClassSelector({ labelEl, listEl, allBtn, noneBtn, onChange }) {
  const selected = loadSelectedClasses();

  function updateHeader() {
    labelEl.textContent = `Target YOLO Classes (${selected.size} / ${AI_CLASSES.length})`;
  }

  function render() {
    updateHeader();
    listEl.innerHTML = "";
    for (const cls of AI_CLASSES) {
      const checked = selected.has(cls);
      const pill = document.createElement("label");
      pill.className = `class-pill${checked ? " selected" : ""}`;
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = checked;
      input.addEventListener("change", () => {
        if (input.checked) selected.add(cls);
        else selected.delete(cls);
        saveSelectedClasses(selected);
        pill.classList.toggle("selected", input.checked);
        updateHeader();
        if (onChange) onChange();
      });
      const text = document.createElement("span");
      text.textContent = cls;
      pill.append(input, text);
      listEl.appendChild(pill);
    }
    if (onChange) onChange();
  }

  allBtn.addEventListener("click", () => {
    AI_CLASSES.forEach((c) => selected.add(c));
    saveSelectedClasses(selected);
    render();
  });

  noneBtn.addEventListener("click", () => {
    selected.clear();
    saveSelectedClasses(selected);
    render();
  });

  render();

  return {
    getSelected: () => AI_CLASSES.filter((c) => selected.has(c)),
    count: () => selected.size,
  };
}
