import { initAiLabeler } from "./ai_labeler.js";
import { createAutoSaveController } from "./autosave.js";
import { initImageDelete } from "./image_delete.js";

const CLASS_PALETTE = [
  "#8b5cf6", // Roboflow purple
  "#10b981", // Mint / teal
  "#0ea5e9", // Sky blue
  "#f59e0b", // Amber
  "#f43f5e", // Coral / rose
  "#84cc16", // Lime
  "#ec4899", // Pink
  "#6366f1", // Indigo
  "#14b8a6", // Teal
  "#f97316", // Orange
];

const HANDLE_SIZE = 7;
const HANDLE_HIT_RADIUS = 9;
const MIN_BOX_PX = 4;

const state = {
  datasets: [],
  currentDatasetId: null,
  currentDataset: null,
  gallery: {
    split: "all",
    classId: null,
    unlabeled: false,
    tag: "",
    query: "",
    showBoxes: true,
    items: [],
    total: 0,
    offset: 0,
    limit: 120,
    availableTags: [],
  },
  annotator: {
    active: false,
    currentIndex: -1,
    meta: null,
    image: null,
    boxes: [],
    savedSnapshot: "[]",
    dirty: false,
    selectedIndex: -1,
    hoveredIndex: -1,
    hiddenClasses: new Set(),
    hiddenBoxIndices: new Set(),
    showAllBoxes: true,
    activeClassId: 0,
    tool: "select", // "select" | "draw" | "pan"
    spacePressed: false,
    zoom: 1,
    panX: 0,
    panY: 0,
    pointerImg: null,
    interaction: null, // drag / resize / draw / pan state
    undoStack: [],
    redoStack: [],
  },
};

const els = {
  galleryView: document.getElementById("gallery-view"),
  annotatorView: document.getElementById("annotator-view"),
  datasetSelect: document.getElementById("dataset-select"),
  datasetStats: document.getElementById("dataset-stats"),
  warningsBanner: document.getElementById("warnings-banner"),
  splitTabs: document.getElementById("split-tabs"),
  classFilterBar: document.getElementById("class-filter-bar"),
  tagFilter: document.getElementById("tag-filter"),
  searchInput: document.getElementById("search-input"),
  galleryShowBoxes: document.getElementById("gallery-show-boxes"),
  refreshBtn: document.getElementById("refresh-btn"),
  galleryGrid: document.getElementById("gallery-grid"),
  galleryPagination: document.getElementById("gallery-pagination"),
  loadMoreBtn: document.getElementById("load-more-btn"),
  galleryCountLabel: document.getElementById("gallery-count-label"),

  backBtn: document.getElementById("back-to-gallery-btn"),
  detailFilename: document.getElementById("detail-filename"),
  copyFilenameBtn: document.getElementById("copy-filename-btn"),
  detailSplitBadge: document.getElementById("detail-split-badge"),
  prevImgBtn: document.getElementById("prev-img-btn"),
  nextImgBtn: document.getElementById("next-img-btn"),
  navCounter: document.getElementById("nav-counter"),
  toolBtns: Array.from(document.querySelectorAll(".tool-btn")),
  undoBtn: document.getElementById("undo-btn"),
  redoBtn: document.getElementById("redo-btn"),
  autosaveToggle: document.getElementById("autosave-toggle"),
  saveBtn: document.getElementById("save-btn"),
  saveBtnText: document.getElementById("save-btn-text"),
  saveDot: document.querySelector(".save-dot"),
  toggleBoxesBtn: document.getElementById("toggle-boxes-btn"),
  downloadLabelBtn: document.getElementById("download-label-btn"),
  shortcutsBtn: document.getElementById("shortcuts-btn"),

  railItems: Array.from(document.querySelectorAll(".rail-item")),
  panelLabels: document.getElementById("panel-labels"),
  panelAttributes: document.getElementById("panel-attributes"),
  panelRaw: document.getElementById("panel-raw"),

  annotationsCount: document.getElementById("annotations-count"),
  datasetSubtitle: document.getElementById("dataset-subtitle"),
  subtabs: Array.from(document.querySelectorAll(".subtab")),
  subtabClasses: document.getElementById("subtab-classes"),
  subtabLayers: document.getElementById("subtab-layers"),
  activeClassSelect: document.getElementById("active-class-select"),
  presentClassesList: document.getElementById("present-classes-list"),
  unusedClassesCard: document.getElementById("unused-classes-card"),
  unusedClassesList: document.getElementById("unused-classes-list"),
  layersList: document.getElementById("layers-list"),

  tagsEmpty: document.getElementById("tags-empty"),
  tagsList: document.getElementById("tags-list"),
  tagInput: document.getElementById("tag-input"),
  tagSuggestions: document.getElementById("tag-suggestions"),
  addTagBtn: document.getElementById("add-tag-btn"),

  attributesContent: document.getElementById("attributes-content"),
  copyRawBtn: document.getElementById("copy-raw-btn"),
  rawYoloPre: document.getElementById("raw-yolo-pre"),
  rawJsonPre: document.getElementById("raw-json-pre"),

  canvasStage: document.getElementById("canvas-stage"),
  canvas: document.getElementById("annotator-canvas"),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  zoomPct: document.getElementById("zoom-pct"),
  zoomFitBtn: document.getElementById("zoom-fit-btn"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomResetBtn: document.getElementById("zoom-reset-btn"),
  statusPill: document.getElementById("canvas-status-pill"),

  shortcutsModal: document.getElementById("shortcuts-modal"),
  closeShortcutsBtn: document.getElementById("close-shortcuts-btn"),
  toast: document.getElementById("toast"),
};

const ctx = els.canvas.getContext("2d");

/* ================= UTILITIES ================= */
function classColor(classId) {
  return CLASS_PALETTE[Math.abs(Number(classId) || 0) % CLASS_PALETTE.length];
}

function className(classId) {
  const classes = state.annotator.meta?.classes || state.currentDataset?.classes || [];
  const found = classes.find((c) => c.id === classId);
  return found ? found.name : `class_${classId}`;
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function cloneBoxes(boxes) {
  return boxes.map((b) => ({
    class_id: b.class_id,
    cx: b.cx,
    cy: b.cy,
    w: b.w,
    h: b.h,
  }));
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

let toastTimer = null;
function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 2200);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const data = await resp.json();
      detail = data.detail || detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return resp.json();
}

function enc(segment) {
  return encodeURIComponent(segment);
}

/* ================= GALLERY ================= */
async function loadDatasets() {
  const data = await apiJson("/api/datasets");
  state.datasets = data.datasets || [];
  els.datasetSelect.innerHTML = "";

  if (!state.datasets.length) {
    els.galleryGrid.innerHTML = `
      <div class="empty-state">
        <h3>No YOLO datasets found</h3>
        <p>Add a dataset folder containing <code>data.yaml</code> inside <code>${data.datasets_root}</code>.</p>
      </div>`;
    return;
  }

  for (const ds of state.datasets) {
    const opt = document.createElement("option");
    opt.value = ds.id;
    opt.textContent = `${ds.name} (${ds.total_images} imgs)`;
    els.datasetSelect.appendChild(opt);
  }

  if (!state.currentDatasetId || !state.datasets.some((d) => d.id === state.currentDatasetId)) {
    state.currentDatasetId = state.datasets[0].id;
  }
  els.datasetSelect.value = state.currentDatasetId;
  await loadGallery(false);
}

function renderDatasetHeader(ds) {
  state.currentDataset = ds;
  els.datasetStats.innerHTML = `
    <span class="stat-pill">${ds.total_images} images</span>
    <span class="stat-pill">${ds.total_boxes} boxes</span>
    <span class="stat-pill">${ds.classes.length} classes</span>
    ${ds.unlabeled_images ? `<span class="stat-pill">${ds.unlabeled_images} unlabeled</span>` : ""}
  `;

  if (ds.warnings && ds.warnings.length) {
    els.warningsBanner.innerHTML = ds.warnings
      .map((w) => `<div><strong>Dataset Warning:</strong> ${escapeHtml(w)}</div>`)
      .join("");
    els.warningsBanner.classList.remove("hidden");
  } else {
    els.warningsBanner.classList.add("hidden");
  }

  // Split tabs
  const splitEntries = [["all", ds.total_images], ...Object.entries(ds.splits)];
  els.splitTabs.innerHTML = splitEntries
    .map(
      ([name, count]) => `
      <button class="split-tab ${state.gallery.split === name ? "active" : ""}" data-split="${name}">
        <span>${name === "all" ? "All" : name}</span>
        <span class="tab-count">${count}</span>
      </button>`
    )
    .join("");

  els.splitTabs.querySelectorAll(".split-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.gallery.split = btn.dataset.split;
      loadGallery(false);
    });
  });

  // Class filter bar
  const chips = [
    `<button class="filter-chip ${state.gallery.classId === null && !state.gallery.unlabeled ? "active" : ""}" data-filter="all">All Classes</button>`,
    ...ds.classes.map(
      (c) => `
      <button class="filter-chip ${state.gallery.classId === c.id ? "active" : ""}" data-class-id="${c.id}">
        <span class="color-dot" style="background:${classColor(c.id)}"></span>
        <span>${escapeHtml(c.name)}</span>
        <span class="muted">(${c.count})</span>
      </button>`
    ),
    `<button class="filter-chip ${state.gallery.unlabeled ? "active" : ""}" data-filter="unlabeled">Unlabeled (${ds.unlabeled_images})</button>`,
  ];
  els.classFilterBar.innerHTML = chips.join("");

  els.classFilterBar.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (chip.dataset.filter === "all") {
        state.gallery.classId = null;
        state.gallery.unlabeled = false;
      } else if (chip.dataset.filter === "unlabeled") {
        state.gallery.classId = null;
        state.gallery.unlabeled = !state.gallery.unlabeled;
      } else {
        const cid = Number(chip.dataset.classId);
        state.gallery.unlabeled = false;
        state.gallery.classId = state.gallery.classId === cid ? null : cid;
      }
      loadGallery(false);
    });
  });
}

function renderTagFilter(availableTags) {
  const current = state.gallery.tag;
  els.tagFilter.innerHTML =
    `<option value="">All Tags</option>` +
    availableTags
      .map((t) => `<option value="${escapeHtml(t)}" ${t === current ? "selected" : ""}>#${escapeHtml(t)}</option>`)
      .join("");
}

async function loadGallery(append = false, { renderGrid = true } = {}) {
  if (!state.currentDatasetId) return;
  state.gallery.offset = append ? state.gallery.items.length : 0;

  const params = new URLSearchParams({
    offset: String(state.gallery.offset),
    limit: String(state.gallery.limit),
  });
  if (state.gallery.split && state.gallery.split !== "all") {
    params.set("split", state.gallery.split);
  }
  if (state.gallery.classId !== null) {
    params.set("class_id", String(state.gallery.classId));
  }
  if (state.gallery.unlabeled) {
    params.set("unlabeled", "true");
  }
  if (state.gallery.tag) {
    params.set("tag", state.gallery.tag);
  }
  if (state.gallery.query.trim()) {
    params.set("q", state.gallery.query.trim());
  }

  const data = await apiJson(
    `/api/datasets/${enc(state.currentDatasetId)}/images?${params.toString()}`
  );
  renderDatasetHeader(data.dataset);
  state.gallery.availableTags = data.available_tags || [];
  renderTagFilter(state.gallery.availableTags);

  state.gallery.total = data.total;
  if (append) {
    const existing = new Set(state.gallery.items.map((it) => `${it.split}\0${it.filename}`));
    const fresh = data.items.filter((it) => !existing.has(`${it.split}\0${it.filename}`));
    state.gallery.items = [...state.gallery.items, ...fresh];
  } else {
    state.gallery.items = data.items;
  }
  if (renderGrid) {
    renderGalleryGrid();
  }
}

function renderGalleryGrid() {
  const items = state.gallery.items;
  if (!items.length) {
    els.galleryGrid.innerHTML = `<div class="empty-state">No images match the current filter.</div>`;
    els.galleryPagination.classList.add("hidden");
    return;
  }

  els.galleryGrid.innerHTML = "";
  const frag = document.createDocumentFragment();

  items.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "gallery-card";

    const thumbUrl = `/api/datasets/${enc(state.currentDatasetId)}/splits/${enc(item.split)}/images/${enc(item.filename)}/thumb?w=480`;
    const svgRects = state.gallery.showBoxes
      ? item.boxes
          .map((b) => {
            const x = ((b.cx - b.w / 2) * 100).toFixed(3);
            const y = ((b.cy - b.h / 2) * 100).toFixed(3);
            const w = (b.w * 100).toFixed(3);
            const h = (b.h * 100).toFixed(3);
            const color = classColor(b.class_id);
            return `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${hexToRgba(color, 0.12)}" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" />`;
          })
          .join("")
      : "";

    const tagSummary = item.tags.length ? ` · ${item.tags.map((t) => `#${escapeHtml(t)}`).join(" ")}` : "";

    card.innerHTML = `
      <div class="thumb-wrap">
        <div class="thumb-stage">
          <img src="${thumbUrl}" alt="${escapeHtml(item.filename)}" loading="lazy" />
          <svg class="thumb-overlay" viewBox="0 0 100 100" preserveAspectRatio="none">${svgRects}</svg>
        </div>
      </div>
      <div class="card-meta">
        <div class="card-filename" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</div>
        <div class="card-footer">
          <span class="split-badge ${item.split}">${item.split}</span>
          <span class="box-badge">${item.box_count} ${item.box_count === 1 ? "box" : "boxes"}${tagSummary}</span>
        </div>
      </div>
    `;

    imageDelete.attachCardSelection(card, item, index);
    card.addEventListener("click", (e) => {
      if (imageDelete.isSelectMode()) {
        imageDelete.toggleItemAt(index, e.shiftKey);
        return;
      }
      openAnnotatorAt(index);
    });
    frag.appendChild(card);
  });

  els.galleryGrid.appendChild(frag);

  if (state.gallery.items.length < state.gallery.total) {
    els.galleryPagination.classList.remove("hidden");
    els.galleryCountLabel.textContent = `Showing ${state.gallery.items.length} of ${state.gallery.total}`;
  } else {
    els.galleryPagination.classList.add("hidden");
  }
}

/* ================= ANNOTATOR LIFECYCLE ================= */
const autoSave = createAutoSaveController({
  delayMs: 600,
  isDirty: () => state.annotator.active && state.annotator.dirty,
  performSave: (options) => saveAnnotations(options),
  onStateChange: () => updateSaveButton(),
});
if (els.autosaveToggle) {
  els.autosaveToggle.checked = autoSave.enabled;
}

function confirmDiscardIfDirty() {
  if (!state.annotator.dirty) return true;
  return window.confirm("You have unsaved bounding-box edits. Discard them and continue?");
}

async function ensureSavedOrConfirmDiscard() {
  if (!state.annotator.dirty && !autoSave.saving) return true;
  if (autoSave.enabled) {
    const saved = await autoSave.flush();
    if (saved) return true;
  }
  return confirmDiscardIfDirty();
}

let isOpeningImage = false;

async function openAnnotatorAt(index) {
  if (index < 0 || isOpeningImage) return;
  if (index >= state.gallery.items.length && state.gallery.items.length >= state.gallery.total) {
    return;
  }
  isOpeningImage = true;
  try {
    if (state.annotator.active && !(await ensureSavedOrConfirmDiscard())) return;
    autoSave.cancelPending();

    while (index >= state.gallery.items.length && state.gallery.items.length < state.gallery.total) {
      const prevLen = state.gallery.items.length;
      await loadGallery(true, { renderGrid: !state.annotator.active });
      if (state.gallery.items.length <= prevLen) break;
    }
    if (index >= state.gallery.items.length) {
      els.nextImgBtn.disabled = true;
      return;
    }

    const item = state.gallery.items[index];
    const meta = await apiJson(
      `/api/datasets/${enc(state.currentDatasetId)}/splits/${enc(item.split)}/images/${enc(item.filename)}/meta`
    );

    const ann = state.annotator;
    ann.active = true;
    ann.currentIndex = index;
    ann.meta = meta;
    ann.boxes = cloneBoxes(meta.boxes);
    ann.savedSnapshot = JSON.stringify(ann.boxes);
    ann.dirty = false;
    ann.selectedIndex = -1;
    ann.hoveredIndex = -1;
    ann.hiddenClasses.clear();
    ann.hiddenBoxIndices.clear();
    ann.undoStack = [];
    ann.redoStack = [];
    ann.interaction = null;

    if (meta.classes.length && !meta.classes.some((c) => c.id === ann.activeClassId)) {
      ann.activeClassId = meta.classes[0].id;
    }

    els.galleryView.classList.add("hidden");
    els.annotatorView.classList.remove("hidden");

    // Header metadata
    const totalCount = Math.max(state.gallery.total, state.gallery.items.length);
    els.detailFilename.textContent = meta.filename;
    els.detailSplitBadge.textContent = meta.split;
    els.detailSplitBadge.className = `split-badge ${meta.split}`;
    els.navCounter.textContent = `${index + 1} / ${totalCount}`;
    els.prevImgBtn.disabled = index <= 0;
    els.nextImgBtn.disabled = index >= totalCount - 1;
    els.datasetSubtitle.textContent = `Dataset: ${meta.dataset_id}`;

    populateActiveClassSelect();
    updateUndoRedoButtons();
    updateSaveButton();
    renderSidebarPanels();

    // Load full-resolution image
    const imgUrl = `/api/datasets/${enc(meta.dataset_id)}/splits/${enc(meta.split)}/images/${enc(meta.filename)}/file`;
    const img = new Image();
    img.onload = () => {
      ann.image = img;
      resizeCanvas();
      fitImageToCanvas();
      renderCanvas();
    };
    img.onerror = () => showToast("Failed to load image file.");
    img.src = imgUrl;
  } finally {
    isOpeningImage = false;
  }
}

async function closeAnnotator() {
  if (!(await ensureSavedOrConfirmDiscard())) return;
  autoSave.cancelPending();
  state.annotator.active = false;
  els.annotatorView.classList.add("hidden");
  els.galleryView.classList.remove("hidden");
  loadGallery(false);
}

/* ================= EDITING & UNDO/REDO ================= */
function pushUndoState() {
  const ann = state.annotator;
  ann.undoStack.push(cloneBoxes(ann.boxes));
  if (ann.undoStack.length > 100) ann.undoStack.shift();
  ann.redoStack = [];
  updateUndoRedoButtons();
}

function markDirtyAndRefresh() {
  const ann = state.annotator;
  ann.dirty = JSON.stringify(ann.boxes) !== ann.savedSnapshot;
  updateSaveButton();
  updateUndoRedoButtons();
  renderSidebarPanels();
  renderCanvas();
  autoSave.schedule();
}

function undo() {
  const ann = state.annotator;
  if (!ann.undoStack.length) return;
  ann.redoStack.push(cloneBoxes(ann.boxes));
  ann.boxes = ann.undoStack.pop();
  ann.selectedIndex = -1;
  markDirtyAndRefresh();
}

function redo() {
  const ann = state.annotator;
  if (!ann.redoStack.length) return;
  ann.undoStack.push(cloneBoxes(ann.boxes));
  ann.boxes = ann.redoStack.pop();
  ann.selectedIndex = -1;
  markDirtyAndRefresh();
}

function updateUndoRedoButtons() {
  els.undoBtn.disabled = !state.annotator.undoStack.length;
  els.redoBtn.disabled = !state.annotator.redoStack.length;
}

function updateSaveButton() {
  const saving = autoSave.saving;
  const dirty = state.annotator.dirty;
  els.saveBtn.classList.toggle("clean", !dirty && !saving);
  els.saveDot.classList.toggle("hidden", !dirty || saving);
  els.saveBtnText.textContent = saving ? "SAVING..." : dirty ? "SAVE" : "SAVED";
}

async function saveAnnotations({ silent = false } = {}) {
  const ann = state.annotator;
  if (!ann.meta) return true;

  const targetDatasetId = ann.meta.dataset_id;
  const targetSplit = ann.meta.split;
  const targetFilename = ann.meta.filename;
  const payloadBoxes = cloneBoxes(ann.boxes);
  const sentSnapshot = JSON.stringify(payloadBoxes);

  try {
    const resp = await apiJson(
      `/api/datasets/${enc(targetDatasetId)}/splits/${enc(targetSplit)}/images/${enc(targetFilename)}/annotations`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ boxes: payloadBoxes }),
      }
    );

    const gItem = state.gallery.items.find(
      (item) => item.split === targetSplit && item.filename === targetFilename
    );
    if (gItem) {
      gItem.boxes = cloneBoxes(resp.boxes);
      gItem.box_count = resp.boxes.length;
    }

    const sameImage =
      ann.meta &&
      ann.meta.dataset_id === targetDatasetId &&
      ann.meta.split === targetSplit &&
      ann.meta.filename === targetFilename;

    if (sameImage) {
      const editedInFlight = JSON.stringify(ann.boxes) !== sentSnapshot;
      ann.meta.raw_label = resp.raw_label;
      ann.meta.label_exists = true;
      if (!editedInFlight) {
        ann.boxes = cloneBoxes(resp.boxes);
      }
      ann.savedSnapshot = JSON.stringify(resp.boxes);
      ann.dirty = JSON.stringify(ann.boxes) !== ann.savedSnapshot;

      updateSaveButton();
      renderSidebarPanels();
      renderCanvas();
    }

    if (!silent) {
      showToast(`Saved ${resp.box_count} ${resp.box_count === 1 ? "box" : "boxes"} to .txt`);
    }
    return true;
  } catch (err) {
    showToast(`Save failed: ${err.message}`);
    return false;
  }
}

function deleteSelectedBox() {
  const ann = state.annotator;
  if (ann.selectedIndex < 0 || ann.selectedIndex >= ann.boxes.length) return;
  pushUndoState();
  ann.boxes.splice(ann.selectedIndex, 1);
  ann.hiddenBoxIndices.clear();
  ann.selectedIndex = -1;
  markDirtyAndRefresh();
}

function setTool(tool) {
  state.annotator.tool = tool;
  els.toolBtns.forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
  updateCanvasCursor();
  renderCanvas();
}

/* ================= SIDEBAR PANELS ================= */
function populateActiveClassSelect() {
  const classes = state.annotator.meta?.classes || [];
  els.activeClassSelect.innerHTML = classes
    .map(
      (c, idx) =>
        `<option value="${c.id}" ${c.id === state.annotator.activeClassId ? "selected" : ""}>[${idx + 1}] ${escapeHtml(c.name)} (id:${c.id})</option>`
    )
    .join("");
}

function renderSidebarPanels() {
  const ann = state.annotator;
  if (!ann.meta) return;

  els.annotationsCount.textContent = String(ann.boxes.length);
  renderClassesSubtab();
  renderLayersSubtab();
  renderTagsSection();
  renderAttributesPanel();
  renderRawPanel();
  updateStatusPill();
}

function renderClassesSubtab() {
  const ann = state.annotator;
  const counts = new Map();
  for (const box of ann.boxes) {
    counts.set(box.class_id, (counts.get(box.class_id) || 0) + 1);
  }

  const definedClasses = ann.meta.classes || [];
  const present = [];
  const unused = [];

  for (const cls of definedClasses) {
    const cnt = counts.get(cls.id) || 0;
    if (cnt > 0) present.push({ ...cls, count: cnt });
    else unused.push(cls);
  }
  // Include any unknown class IDs present in labels
  for (const [cid, cnt] of counts.entries()) {
    if (!definedClasses.some((c) => c.id === cid)) {
      present.push({ id: cid, name: `unknown_${cid}`, count: cnt });
    }
  }

  if (!present.length) {
    els.presentClassesList.innerHTML = `<div class="muted" style="padding:8px 4px;font-size:12px;">No annotations on this image. Press <strong>B</strong> to draw.</div>`;
  } else {
    els.presentClassesList.innerHTML = present
      .map((c) => {
        const isHidden = ann.hiddenClasses.has(c.id);
        return `
        <div class="class-row ${isHidden ? "hidden-class" : ""}" data-class-id="${c.id}" title="Click to toggle visibility">
          <div class="class-row-left">
            <span class="color-dot" style="background:${classColor(c.id)}"></span>
            <span class="class-row-name">${escapeHtml(c.name)}</span>
          </div>
          <div class="class-row-right">
            <span class="count-pill">${c.count}</span>
          </div>
        </div>`;
      })
      .join("");

    els.presentClassesList.querySelectorAll(".class-row").forEach((row) => {
      row.addEventListener("click", () => {
        const cid = Number(row.dataset.classId);
        if (ann.hiddenClasses.has(cid)) ann.hiddenClasses.delete(cid);
        else ann.hiddenClasses.add(cid);
        renderClassesSubtab();
        renderCanvas();
      });
    });
  }

  if (unused.length) {
    els.unusedClassesCard.classList.remove("hidden");
    els.unusedClassesList.innerHTML = unused
      .map(
        (c) => `
        <button class="unused-item" data-class-id="${c.id}" title="Click to draw '${escapeHtml(c.name)}'">
          <span class="color-dot" style="background:${classColor(c.id)};width:8px;height:8px;"></span>
          <span>${escapeHtml(c.name)}</span>
        </button>`
      )
      .join("");
    els.unusedClassesList.querySelectorAll(".unused-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        ann.activeClassId = Number(btn.dataset.classId);
        els.activeClassSelect.value = String(ann.activeClassId);
        setTool("draw");
        showToast(`Drawing class: ${className(ann.activeClassId)}`);
      });
    });
  } else {
    els.unusedClassesCard.classList.add("hidden");
  }
}

function renderLayersSubtab() {
  const ann = state.annotator;
  const classes = ann.meta.classes || [];
  const imgW = ann.meta.width || 1;
  const imgH = ann.meta.height || 1;

  if (!ann.boxes.length) {
    els.layersList.innerHTML = `<div class="muted" style="padding:8px 4px;font-size:12px;">No layers yet.</div>`;
    return;
  }

  els.layersList.innerHTML = "";
  ann.boxes.forEach((box, idx) => {
    const row = document.createElement("div");
    row.className = `layer-row ${ann.selectedIndex === idx ? "selected" : ""} ${ann.hiddenBoxIndices.has(idx) ? "hidden-layer" : ""}`;

    const pw = Math.round(box.w * imgW);
    const ph = Math.round(box.h * imgH);
    const options = classes
      .map(
        (c) =>
          `<option value="${c.id}" ${c.id === box.class_id ? "selected" : ""}>${escapeHtml(c.name)}</option>`
      )
      .join("");

    row.innerHTML = `
      <span class="layer-index">#${idx + 1}</span>
      <span class="color-dot" style="background:${classColor(box.class_id)}"></span>
      <select class="layer-select">${options}</select>
      <span class="layer-dims">${pw}×${ph}</span>
      <button class="icon-btn small layer-eye" title="Hide/show layer">👁</button>
      <button class="icon-btn small layer-del" title="Delete box">×</button>
    `;

    row.addEventListener("click", (e) => {
      if (e.target.closest("select, button")) return;
      ann.selectedIndex = idx;
      renderLayersSubtab();
      renderCanvas();
      updateStatusPill();
    });

    row.querySelector(".layer-select").addEventListener("change", (e) => {
      pushUndoState();
      ann.boxes[idx].class_id = Number(e.target.value);
      ann.selectedIndex = idx;
      markDirtyAndRefresh();
    });

    row.querySelector(".layer-eye").addEventListener("click", () => {
      if (ann.hiddenBoxIndices.has(idx)) ann.hiddenBoxIndices.delete(idx);
      else ann.hiddenBoxIndices.add(idx);
      renderLayersSubtab();
      renderCanvas();
    });

    row.querySelector(".layer-del").addEventListener("click", () => {
      ann.selectedIndex = idx;
      deleteSelectedBox();
    });

    els.layersList.appendChild(row);
  });
}

function renderTagsSection() {
  const tags = state.annotator.meta?.tags || [];
  const available = state.annotator.meta?.available_tags || [];
  els.tagSuggestions.innerHTML = available
    .map((t) => `<option value="${escapeHtml(t)}"></option>`)
    .join("");

  if (!tags.length) {
    els.tagsEmpty.classList.remove("hidden");
    els.tagsList.innerHTML = "";
    return;
  }

  els.tagsEmpty.classList.add("hidden");
  els.tagsList.innerHTML = tags
    .map(
      (tag) => `
      <span class="tag-chip">
        <span>${escapeHtml(tag)}</span>
        <button data-remove-tag="${escapeHtml(tag)}" title="Remove tag">&times;</button>
      </span>`
    )
    .join("");

  els.tagsList.querySelectorAll("button[data-remove-tag]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.removeTag;
      saveTags(tags.filter((t) => t !== target));
    });
  });
}

async function saveTags(newTags) {
  const ann = state.annotator;
  if (!ann.meta) return;
  try {
    const resp = await apiJson(
      `/api/datasets/${enc(ann.meta.dataset_id)}/splits/${enc(ann.meta.split)}/images/${enc(ann.meta.filename)}/tags`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tags: newTags }),
      }
    );
    ann.meta.tags = resp.tags;
    ann.meta.available_tags = resp.available_tags;
    const gItem = state.gallery.items[ann.currentIndex];
    if (gItem) gItem.tags = resp.tags;
    renderTagsSection();
  } catch (err) {
    showToast(`Tag update failed: ${err.message}`);
  }
}

function renderAttributesPanel() {
  const meta = state.annotator.meta;
  if (!meta) return;
  const aspect = meta.height ? (meta.width / meta.height).toFixed(2) : "-";
  const rows = [
    ["Filename", meta.filename],
    ["Split", meta.split],
    ["Dimensions", `${meta.width} × ${meta.height} px (aspect ${aspect})`],
    ["File Size", formatBytes(meta.file_size)],
    ["Annotation Count", String(state.annotator.boxes.length)],
    ["Label File", meta.label_path],
    ["Label File Exists", meta.label_exists ? "Yes" : "No (will be created on Save)"],
  ];
  if (meta.parse_warnings?.length) {
    rows.push(["Parse Warnings", meta.parse_warnings.join(" | ")]);
  }
  els.attributesContent.innerHTML = rows
    .map(
      ([label, val]) => `
      <div class="attr-row">
        <span class="attr-label">${escapeHtml(label)}</span>
        <span class="attr-value">${escapeHtml(val)}</span>
      </div>`
    )
    .join("");
}

function boxesToYoloText(boxes) {
  return boxes
    .map(
      (b) =>
        `${b.class_id} ${b.cx.toFixed(6)} ${b.cy.toFixed(6)} ${b.w.toFixed(6)} ${b.h.toFixed(6)}`
    )
    .join("\n");
}

function renderRawPanel() {
  const ann = state.annotator;
  if (!ann.meta) return;
  const yoloText = boxesToYoloText(ann.boxes);
  els.rawYoloPre.textContent = yoloText || "(empty — no annotations)";

  const imgW = ann.meta.width || 1;
  const imgH = ann.meta.height || 1;
  const jsonObj = {
    image: ann.meta.filename,
    width: imgW,
    height: imgH,
    annotations: ann.boxes.map((b, i) => ({
      index: i,
      class_id: b.class_id,
      class: className(b.class_id),
      yolo: { cx: +b.cx.toFixed(6), cy: +b.cy.toFixed(6), w: +b.w.toFixed(6), h: +b.h.toFixed(6) },
      bbox_xyxy: [
        Math.round((b.cx - b.w / 2) * imgW),
        Math.round((b.cy - b.h / 2) * imgH),
        Math.round((b.cx + b.w / 2) * imgW),
        Math.round((b.cy + b.h / 2) * imgH),
      ],
    })),
  };
  els.rawJsonPre.textContent = JSON.stringify(jsonObj, null, 2);
}

/* ================= CANVAS & COORDINATES ================= */
function resizeCanvas() {
  const rect = els.canvasStage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  els.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function fitImageToCanvas() {
  const ann = state.annotator;
  if (!ann.image) return;
  const rect = els.canvasStage.getBoundingClientRect();
  const pad = 44;
  const availW = Math.max(50, rect.width - pad * 2);
  const availH = Math.max(50, rect.height - pad * 2);
  const scale = Math.min(availW / ann.image.naturalWidth, availH / ann.image.naturalHeight, 2.5);
  ann.zoom = scale;
  ann.panX = (rect.width - ann.image.naturalWidth * scale) / 2;
  ann.panY = (rect.height - ann.image.naturalHeight * scale) / 2;
  updateZoomLabel();
}

function zoomAt(factor, screenX, screenY) {
  const ann = state.annotator;
  const nextZoom = Math.max(0.1, Math.min(12, ann.zoom * factor));
  const imgX = (screenX - ann.panX) / ann.zoom;
  const imgY = (screenY - ann.panY) / ann.zoom;
  ann.zoom = nextZoom;
  ann.panX = screenX - imgX * nextZoom;
  ann.panY = screenY - imgY * nextZoom;
  updateZoomLabel();
  renderCanvas();
}

function updateZoomLabel() {
  els.zoomPct.textContent = `${Math.round(state.annotator.zoom * 100)}%`;
}

function screenToImage(sx, sy) {
  const ann = state.annotator;
  return {
    x: (sx - ann.panX) / ann.zoom,
    y: (sy - ann.panY) / ann.zoom,
  };
}

function imageToScreen(ix, iy) {
  const ann = state.annotator;
  return {
    x: ann.panX + ix * ann.zoom,
    y: ann.panY + iy * ann.zoom,
  };
}

function boxToImageRect(box) {
  const img = state.annotator.image;
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  return {
    x1: (box.cx - box.w / 2) * w,
    y1: (box.cy - box.h / 2) * h,
    x2: (box.cx + box.w / 2) * w,
    y2: (box.cy + box.h / 2) * h,
  };
}

function imageRectToBox(classId, x1, y1, x2, y2) {
  const img = state.annotator.image;
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const cx1 = Math.max(0, Math.min(w, Math.min(x1, x2)));
  const cy1 = Math.max(0, Math.min(h, Math.min(y1, y2)));
  const cx2 = Math.max(0, Math.min(w, Math.max(x1, x2)));
  const cy2 = Math.max(0, Math.min(h, Math.max(y1, y2)));
  return {
    class_id: classId,
    cx: (cx1 + cx2) / 2 / w,
    cy: (cy1 + cy2) / 2 / h,
    w: (cx2 - cx1) / w,
    h: (cy2 - cy1) / h,
  };
}

function isBoxVisible(box, idx) {
  const ann = state.annotator;
  if (!ann.showAllBoxes) return false;
  if (ann.hiddenClasses.has(box.class_id)) return false;
  if (ann.hiddenBoxIndices.has(idx)) return false;
  return true;
}

function getBoxHandlesScreen(box) {
  const r = boxToImageRect(box);
  const p1 = imageToScreen(r.x1, r.y1);
  const p2 = imageToScreen(r.x2, r.y2);
  const mx = (p1.x + p2.x) / 2;
  const my = (p1.y + p2.y) / 2;
  return [
    { name: "nw", x: p1.x, y: p1.y, cursor: "nwse-resize" },
    { name: "n", x: mx, y: p1.y, cursor: "ns-resize" },
    { name: "ne", x: p2.x, y: p1.y, cursor: "nesw-resize" },
    { name: "e", x: p2.x, y: my, cursor: "ew-resize" },
    { name: "se", x: p2.x, y: p2.y, cursor: "nwse-resize" },
    { name: "s", x: mx, y: p2.y, cursor: "ns-resize" },
    { name: "sw", x: p1.x, y: p2.y, cursor: "nesw-resize" },
    { name: "w", x: p1.x, y: my, cursor: "ew-resize" },
  ];
}

function hitTestHandle(sx, sy) {
  const ann = state.annotator;
  if (ann.selectedIndex < 0 || !ann.image) return null;
  const box = ann.boxes[ann.selectedIndex];
  if (!box || !isBoxVisible(box, ann.selectedIndex)) return null;
  for (const h of getBoxHandlesScreen(box)) {
    if (Math.abs(sx - h.x) <= HANDLE_HIT_RADIUS && Math.abs(sy - h.y) <= HANDLE_HIT_RADIUS) {
      return h;
    }
  }
  return null;
}

function hitTestBox(sx, sy) {
  const ann = state.annotator;
  if (!ann.image) return -1;
  const pt = screenToImage(sx, sy);
  let bestIdx = -1;
  let bestArea = Infinity;

  ann.boxes.forEach((box, idx) => {
    if (!isBoxVisible(box, idx)) return;
    const r = boxToImageRect(box);
    if (pt.x >= r.x1 && pt.x <= r.x2 && pt.y >= r.y1 && pt.y <= r.y2) {
      const area = (r.x2 - r.x1) * (r.y2 - r.y1);
      if (area < bestArea) {
        bestArea = area;
        bestIdx = idx;
      }
    }
  });
  return bestIdx;
}

function renderCanvas() {
  const ann = state.annotator;
  const rect = els.canvasStage.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!ann.image) return;

  const imgW = ann.image.naturalWidth;
  const imgH = ann.image.naturalHeight;
  const drawX = ann.panX;
  const drawY = ann.panY;
  const drawW = imgW * ann.zoom;
  const drawH = imgH * ann.zoom;

  // Subtle shadow behind image frame
  ctx.save();
  ctx.shadowColor = "rgba(17, 24, 39, 0.14)";
  ctx.shadowBlur = 18;
  ctx.fillStyle = "#111827";
  ctx.fillRect(drawX, drawY, drawW, drawH);
  ctx.restore();

  ctx.imageSmoothingEnabled = ann.zoom < 3;
  ctx.drawImage(ann.image, drawX, drawY, drawW, drawH);

  // Draw bounding boxes
  ann.boxes.forEach((box, idx) => {
    if (!isBoxVisible(box, idx)) return;
    const r = boxToImageRect(box);
    const p1 = imageToScreen(r.x1, r.y1);
    const p2 = imageToScreen(r.x2, r.y2);
    const bw = p2.x - p1.x;
    const bh = p2.y - p1.y;
    const color = classColor(box.class_id);
    const isSelected = idx === ann.selectedIndex;
    const isHovered = idx === ann.hoveredIndex;

    ctx.fillStyle = hexToRgba(color, isSelected ? 0.2 : isHovered ? 0.14 : 0.06);
    ctx.fillRect(p1.x, p1.y, bw, bh);

    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 2.5 : 2;
    ctx.strokeRect(p1.x, p1.y, bw, bh);

    // Label tag above/inside box when selected or hovered or reasonably sized
    if (isSelected || isHovered || bw > 36) {
      const label = className(box.class_id);
      ctx.font = "600 11px Inter, sans-serif";
      const tw = ctx.measureText(label).width;
      const pillH = 18;
      const pillW = tw + 10;
      const pillX = p1.x;
      const pillY = p1.y - pillH >= 0 ? p1.y - pillH : p1.y;
      ctx.fillStyle = color;
      ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, pillX + 5, pillY + 13);
    }

    if (isSelected) {
      for (const h of getBoxHandlesScreen(box)) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.fillRect(h.x - HANDLE_SIZE / 2, h.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
        ctx.strokeRect(h.x - HANDLE_SIZE / 2, h.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
      }
    }
  });

  // Draft box during Draw tool
  if (ann.interaction?.type === "draw") {
    const { x1, y1, x2, y2 } = ann.interaction;
    const p1 = imageToScreen(Math.min(x1, x2), Math.min(y1, y2));
    const p2 = imageToScreen(Math.max(x1, x2), Math.max(y1, y2));
    const color = classColor(ann.activeClassId);
    ctx.fillStyle = hexToRgba(color, 0.16);
    ctx.fillRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
    ctx.setLineDash([]);
  }

  // Roboflow-style dashed crosshair guides in Draw mode
  if (ann.tool === "draw" && !ann.spacePressed && ann.pointerImg) {
    const p = imageToScreen(ann.pointerImg.x, ann.pointerImg.y);
    if (p.x >= drawX && p.x <= drawX + drawW && p.y >= drawY && p.y <= drawY + drawH) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(drawX, p.y);
      ctx.lineTo(drawX + drawW, p.y);
      ctx.moveTo(p.x, drawY);
      ctx.lineTo(p.x, drawY + drawH);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function updateCanvasCursor(sx = null, sy = null) {
  const ann = state.annotator;
  if (ann.interaction?.type === "pan") {
    els.canvas.style.cursor = "grabbing";
    return;
  }
  if (ann.tool === "pan" || ann.spacePressed) {
    els.canvas.style.cursor = "grab";
    return;
  }
  if (ann.tool === "draw") {
    els.canvas.style.cursor = "crosshair";
    return;
  }
  if (sx !== null && sy !== null) {
    const handle = hitTestHandle(sx, sy);
    if (handle) {
      els.canvas.style.cursor = handle.cursor;
      return;
    }
    const hitIdx = hitTestBox(sx, sy);
    if (hitIdx >= 0) {
      els.canvas.style.cursor = "move";
      return;
    }
  }
  els.canvas.style.cursor = "default";
}

function updateStatusPill() {
  const ann = state.annotator;
  if (!ann.meta) {
    els.statusPill.textContent = "";
    return;
  }
  if (ann.tool === "draw") {
    els.statusPill.textContent = `DRAW: ${className(ann.activeClassId)} (keys 1-9 switch class)`;
    return;
  }
  if (ann.selectedIndex >= 0 && ann.boxes[ann.selectedIndex]) {
    const b = ann.boxes[ann.selectedIndex];
    const pw = Math.round(b.w * ann.meta.width);
    const ph = Math.round(b.h * ann.meta.height);
    els.statusPill.textContent = `SELECTED #${ann.selectedIndex + 1} · ${className(b.class_id)} · ${pw}×${ph}px (Del to delete)`;
    return;
  }
  els.statusPill.textContent = `${ann.meta.width}×${ann.meta.height}px · ${ann.boxes.length} boxes`;
}

/* ================= CANVAS POINTER EVENTS ================= */
function getCanvasCoords(e) {
  const rect = els.canvas.getBoundingClientRect();
  return { sx: e.clientX - rect.left, sy: e.clientY - rect.top };
}

els.canvas.addEventListener("mousedown", (e) => {
  const ann = state.annotator;
  if (!ann.image) return;
  const { sx, sy } = getCanvasCoords(e);

  // Middle click, Space+drag, or Pan tool
  if (e.button === 1 || ann.spacePressed || ann.tool === "pan") {
    e.preventDefault();
    ann.interaction = {
      type: "pan",
      startSx: sx,
      startSy: sy,
      origPanX: ann.panX,
      origPanY: ann.panY,
    };
    updateCanvasCursor();
    return;
  }
  if (e.button !== 0) return;

  const imgPt = screenToImage(sx, sy);
  const clampedX = Math.max(0, Math.min(ann.image.naturalWidth, imgPt.x));
  const clampedY = Math.max(0, Math.min(ann.image.naturalHeight, imgPt.y));

  if (ann.tool === "draw") {
    ann.interaction = {
      type: "draw",
      x1: clampedX,
      y1: clampedY,
      x2: clampedX,
      y2: clampedY,
    };
    renderCanvas();
    return;
  }

  // Select / Move / Resize mode
  const handle = hitTestHandle(sx, sy);
  if (handle && ann.selectedIndex >= 0) {
    const rect = boxToImageRect(ann.boxes[ann.selectedIndex]);
    ann.interaction = {
      type: "resize",
      index: ann.selectedIndex,
      handle: handle.name,
      origRect: rect,
      origBoxes: cloneBoxes(ann.boxes),
      changed: false,
    };
    return;
  }

  const hitIdx = hitTestBox(sx, sy);
  ann.selectedIndex = hitIdx;
  if (hitIdx >= 0) {
    const rect = boxToImageRect(ann.boxes[hitIdx]);
    ann.interaction = {
      type: "move",
      index: hitIdx,
      startImgX: imgPt.x,
      startImgY: imgPt.y,
      origRect: rect,
      origBoxes: cloneBoxes(ann.boxes),
      changed: false,
    };
  }
  renderLayersSubtab();
  renderCanvas();
  updateStatusPill();
});

window.addEventListener("mousemove", (e) => {
  const ann = state.annotator;
  if (!ann.active || !ann.image) return;
  const { sx, sy } = getCanvasCoords(e);
  const imgPt = screenToImage(sx, sy);
  ann.pointerImg = imgPt;

  const inter = ann.interaction;
  if (!inter) {
    const prevHover = ann.hoveredIndex;
    ann.hoveredIndex = ann.tool === "select" && !ann.spacePressed ? hitTestBox(sx, sy) : -1;
    updateCanvasCursor(sx, sy);
    if (prevHover !== ann.hoveredIndex || ann.tool === "draw") {
      renderCanvas();
    }
    return;
  }

  const imgW = ann.image.naturalWidth;
  const imgH = ann.image.naturalHeight;

  if (inter.type === "pan") {
    ann.panX = inter.origPanX + (sx - inter.startSx);
    ann.panY = inter.origPanY + (sy - inter.startSy);
    renderCanvas();
    return;
  }

  if (inter.type === "draw") {
    inter.x2 = Math.max(0, Math.min(imgW, imgPt.x));
    inter.y2 = Math.max(0, Math.min(imgH, imgPt.y));
    renderCanvas();
    return;
  }

  if (inter.type === "move") {
    const dx = imgPt.x - inter.startImgX;
    const dy = imgPt.y - inter.startImgY;
    const bw = inter.origRect.x2 - inter.origRect.x1;
    const bh = inter.origRect.y2 - inter.origRect.y1;
    const nx1 = Math.max(0, Math.min(imgW - bw, inter.origRect.x1 + dx));
    const ny1 = Math.max(0, Math.min(imgH - bh, inter.origRect.y1 + dy));
    ann.boxes[inter.index] = imageRectToBox(
      ann.boxes[inter.index].class_id,
      nx1,
      ny1,
      nx1 + bw,
      ny1 + bh
    );
    inter.changed = true;
    renderCanvas();
    updateStatusPill();
    return;
  }

  if (inter.type === "resize") {
    const cx = Math.max(0, Math.min(imgW, imgPt.x));
    const cy = Math.max(0, Math.min(imgH, imgPt.y));
    let { x1, y1, x2, y2 } = inter.origRect;
    const h = inter.handle;
    if (h.includes("w")) x1 = Math.min(cx, x2 - MIN_BOX_PX);
    if (h.includes("e")) x2 = Math.max(cx, x1 + MIN_BOX_PX);
    if (h.includes("n")) y1 = Math.min(cy, y2 - MIN_BOX_PX);
    if (h.includes("s")) y2 = Math.max(cy, y1 + MIN_BOX_PX);
    ann.boxes[inter.index] = imageRectToBox(ann.boxes[inter.index].class_id, x1, y1, x2, y2);
    inter.changed = true;
    renderCanvas();
    updateStatusPill();
  }
});

window.addEventListener("mouseup", () => {
  const ann = state.annotator;
  const inter = ann.interaction;
  if (!inter) return;
  ann.interaction = null;

  if (inter.type === "draw") {
    const wPx = Math.abs(inter.x2 - inter.x1);
    const hPx = Math.abs(inter.y2 - inter.y1);
    if (wPx >= MIN_BOX_PX && hPx >= MIN_BOX_PX) {
      pushUndoState();
      const box = imageRectToBox(ann.activeClassId, inter.x1, inter.y1, inter.x2, inter.y2);
      ann.boxes.push(box);
      ann.selectedIndex = ann.boxes.length - 1;
      markDirtyAndRefresh();
    } else {
      renderCanvas();
    }
  } else if ((inter.type === "move" || inter.type === "resize") && inter.changed) {
    ann.undoStack.push(inter.origBoxes);
    if (ann.undoStack.length > 100) ann.undoStack.shift();
    ann.redoStack = [];
    markDirtyAndRefresh();
  }
  updateCanvasCursor();
});

els.canvas.addEventListener(
  "wheel",
  (e) => {
    if (!state.annotator.image) return;
    e.preventDefault();
    const { sx, sy } = getCanvasCoords(e);
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    zoomAt(factor, sx, sy);
  },
  { passive: false }
);

/* ================= GLOBAL CONTROLS & SHORTCUTS ================= */
els.datasetSelect.addEventListener("change", () => {
  imageDelete.resetSelection();
  state.currentDatasetId = els.datasetSelect.value;
  state.gallery.split = "all";
  state.gallery.classId = null;
  state.gallery.unlabeled = false;
  state.gallery.tag = "";
  loadGallery(false);
});

els.tagFilter.addEventListener("change", () => {
  state.gallery.tag = els.tagFilter.value;
  loadGallery(false);
});

let searchDebounce = null;
els.searchInput.addEventListener("input", () => {
  clearTimeout(searchDebounce);
  searchDebounce = setTimeout(() => {
    state.gallery.query = els.searchInput.value;
    loadGallery(false);
  }, 180);
});

els.galleryShowBoxes.addEventListener("change", () => {
  state.gallery.showBoxes = els.galleryShowBoxes.checked;
  renderGalleryGrid();
});

els.refreshBtn.addEventListener("click", () => loadDatasets());

els.loadMoreBtn.addEventListener("click", () => {
  loadGallery(true);
});

els.backBtn.addEventListener("click", closeAnnotator);
els.prevImgBtn.addEventListener("click", () => openAnnotatorAt(state.annotator.currentIndex - 1));
els.nextImgBtn.addEventListener("click", () => openAnnotatorAt(state.annotator.currentIndex + 1));

els.copyFilenameBtn.addEventListener("click", async () => {
  if (!state.annotator.meta) return;
  await navigator.clipboard.writeText(state.annotator.meta.filename);
  showToast("Filename copied");
});

els.copyRawBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(boxesToYoloText(state.annotator.boxes));
  showToast("YOLO .txt copied");
});

els.toolBtns.forEach((btn) => btn.addEventListener("click", () => setTool(btn.dataset.tool)));
els.undoBtn.addEventListener("click", undo);
els.redoBtn.addEventListener("click", redo);
els.saveBtn.addEventListener("click", () => autoSave.saveNow());
if (els.autosaveToggle) {
  els.autosaveToggle.addEventListener("change", (e) => {
    autoSave.setEnabled(e.target.checked);
    showToast(e.target.checked ? "Auto-save enabled" : "Auto-save disabled");
  });
}

els.toggleBoxesBtn.addEventListener("click", () => {
  state.annotator.showAllBoxes = !state.annotator.showAllBoxes;
  els.toggleBoxesBtn.classList.toggle("active", !state.annotator.showAllBoxes);
  renderCanvas();
});

els.downloadLabelBtn.addEventListener("click", () => {
  const meta = state.annotator.meta;
  if (!meta) return;
  const url = `/api/datasets/${enc(meta.dataset_id)}/splits/${enc(meta.split)}/images/${enc(meta.filename)}/label`;
  window.open(url, "_blank");
});

els.shortcutsBtn.addEventListener("click", () => els.shortcutsModal.classList.remove("hidden"));
els.closeShortcutsBtn.addEventListener("click", () => els.shortcutsModal.classList.add("hidden"));
els.shortcutsModal.addEventListener("click", (e) => {
  if (e.target === els.shortcutsModal) els.shortcutsModal.classList.add("hidden");
});

els.railItems.forEach((btn) => {
  btn.addEventListener("click", () => {
    const panel = btn.dataset.panel;
    els.railItems.forEach((b) => b.classList.toggle("active", b === btn));
    els.panelLabels.classList.toggle("hidden", panel !== "labels");
    els.panelAttributes.classList.toggle("hidden", panel !== "attributes");
    els.panelRaw.classList.toggle("hidden", panel !== "raw");
  });
});

els.subtabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.subtab;
    els.subtabs.forEach((b) => b.classList.toggle("active", b === btn));
    els.subtabClasses.classList.toggle("hidden", tab !== "classes");
    els.subtabLayers.classList.toggle("hidden", tab !== "layers");
  });
});

els.activeClassSelect.addEventListener("change", () => {
  state.annotator.activeClassId = Number(els.activeClassSelect.value);
  updateStatusPill();
});

function handleAddTag() {
  const raw = els.tagInput.value.trim();
  if (!raw || !state.annotator.meta) return;
  const current = state.annotator.meta.tags || [];
  if (!current.includes(raw)) {
    saveTags([...current, raw]);
  }
  els.tagInput.value = "";
}

els.addTagBtn.addEventListener("click", handleAddTag);
els.tagInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    handleAddTag();
  }
});

// Zoom controls
els.zoomInBtn.addEventListener("click", () => {
  const rect = els.canvasStage.getBoundingClientRect();
  zoomAt(1.25, rect.width / 2, rect.height / 2);
});
els.zoomOutBtn.addEventListener("click", () => {
  const rect = els.canvasStage.getBoundingClientRect();
  zoomAt(1 / 1.25, rect.width / 2, rect.height / 2);
});
els.zoomFitBtn.addEventListener("click", () => {
  fitImageToCanvas();
  renderCanvas();
});
els.zoomResetBtn.addEventListener("click", () => {
  fitImageToCanvas();
  renderCanvas();
});

window.addEventListener("resize", () => {
  if (!state.annotator.active) return;
  resizeCanvas();
  renderCanvas();
});

window.addEventListener("beforeunload", (e) => {
  if (state.annotator.active && (state.annotator.dirty || autoSave.saving)) {
    e.preventDefault();
    e.returnValue = "";
  }
});

window.addEventListener("keydown", (e) => {
  if (!state.annotator.active) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

  const ann = state.annotator;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    autoSave.saveNow();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    if (e.shiftKey) redo();
    else undo();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
    e.preventDefault();
    redo();
    return;
  }

  if (e.code === "Space") {
    e.preventDefault();
    ann.spacePressed = true;
    updateCanvasCursor();
    return;
  }

  if (e.key === "v" || e.key === "V") setTool("select");
  else if (e.key === "b" || e.key === "B") setTool("draw");
  else if (e.key === "h" || e.key === "H") setTool("pan");
  else if (e.key === "e" || e.key === "E") els.toggleBoxesBtn.click();
  else if (e.key === "f" || e.key === "F" || e.key === "0") {
    fitImageToCanvas();
    renderCanvas();
  } else if (e.key === "+" || e.key === "=") els.zoomInBtn.click();
  else if (e.key === "-") els.zoomOutBtn.click();
  else if (e.key === "Delete" || e.key === "Backspace") {
    e.preventDefault();
    deleteSelectedBox();
  } else if (e.key === "ArrowLeft" || e.key === "[") {
    openAnnotatorAt(ann.currentIndex - 1);
  } else if (e.key === "ArrowRight" || e.key === "]") {
    openAnnotatorAt(ann.currentIndex + 1);
  } else if (e.key === "?") {
    els.shortcutsModal.classList.toggle("hidden");
  } else if (e.key === "Escape") {
    if (!els.shortcutsModal.classList.contains("hidden")) {
      els.shortcutsModal.classList.add("hidden");
    } else if (ann.selectedIndex >= 0) {
      ann.selectedIndex = -1;
      renderLayersSubtab();
      renderCanvas();
      updateStatusPill();
    } else {
      closeAnnotator();
    }
  } else if (/^[1-9]$/.test(e.key)) {
    const classes = ann.meta?.classes || [];
    const idx = Number(e.key) - 1;
    if (classes[idx]) {
      ann.activeClassId = classes[idx].id;
      els.activeClassSelect.value = String(ann.activeClassId);
      if (ann.selectedIndex >= 0 && ann.boxes[ann.selectedIndex]) {
        pushUndoState();
        ann.boxes[ann.selectedIndex].class_id = ann.activeClassId;
        markDirtyAndRefresh();
      } else {
        updateStatusPill();
        showToast(`Active class: ${classes[idx].name}`);
      }
    }
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    state.annotator.spacePressed = false;
    updateCanvasCursor();
  }
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

const imageDelete = initImageDelete({
  apiJson,
  enc,
  showToast,
  getCurrentDatasetId: () => state.currentDatasetId,
  getGalleryItems: () => state.gallery.items,
  onGalleryMutated: () => loadDatasets(),
  getAnnotatorState: () => state.annotator,
  onAfterSingleDelete: async (deletedIndex) => {
    autoSave.cancelPending();
    state.annotator.dirty = false;
    state.gallery.items.splice(deletedIndex, 1);
    state.gallery.total = Math.max(0, state.gallery.total - 1);
    if (state.gallery.total === 0) {
      state.annotator.active = false;
      els.annotatorView.classList.add("hidden");
      els.galleryView.classList.remove("hidden");
      await loadDatasets();
      return;
    }
    const nextIndex = Math.min(deletedIndex, state.gallery.total - 1);
    await openAnnotatorAt(nextIndex);
  },
});

initAiLabeler({
  apiJson,
  showToast,
  getDatasets: () => state.datasets,
  getCurrentDatasetId: () => state.currentDatasetId,
  onOpenDataset: async (datasetId) => {
    if (state.annotator.active) {
      await closeAnnotator();
    }
    state.currentDatasetId = datasetId;
    await loadDatasets();
  },
});

loadDatasets();
