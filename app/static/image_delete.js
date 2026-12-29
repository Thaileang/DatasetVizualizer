/**
 * Single-image delete (annotator) and multi-select batch delete (gallery).
 */
export function initImageDelete({
  apiJson,
  enc,
  showToast,
  getCurrentDatasetId,
  getGalleryItems,
  onGalleryMutated,
  getAnnotatorState,
  onAfterSingleDelete,
}) {
  let selectMode = false;
  let lastCheckedIndex = -1;
  const selectedKeys = new Set();

  const els = {
    toggleSelectBtn: document.getElementById("gallery-select-btn"),
    bulkBar: document.getElementById("gallery-bulk-bar"),
    bulkCount: document.getElementById("bulk-selected-count"),
    bulkSelectAllBtn: document.getElementById("bulk-select-all-btn"),
    bulkClearBtn: document.getElementById("bulk-clear-btn"),
    bulkDeleteBtn: document.getElementById("bulk-delete-btn"),
    bulkDoneBtn: document.getElementById("bulk-done-btn"),
    annotatorDeleteBtn: document.getElementById("delete-image-btn"),
  };

  function itemKey(item) {
    return `${item.split}\0${item.filename}`;
  }

  function updateBulkBar() {
    els.toggleSelectBtn.classList.toggle("active", selectMode);
    els.bulkBar.classList.toggle("hidden", !selectMode);
    els.bulkCount.textContent = `${selectedKeys.size} selected`;
    els.bulkDeleteBtn.disabled = selectedKeys.size === 0;
    els.bulkDeleteBtn.textContent = selectedKeys.size
      ? `Delete Selected (${selectedKeys.size})`
      : "Delete Selected";
  }

  function setSelectMode(enabled) {
    selectMode = Boolean(enabled);
    if (!selectMode) {
      selectedKeys.clear();
      lastCheckedIndex = -1;
    }
    updateBulkBar();
    document.getElementById("gallery-grid").classList.toggle("select-mode", selectMode);
    syncCardVisuals();
  }

  function syncCardVisuals() {
    const cards = document.querySelectorAll("#gallery-grid .gallery-card");
    cards.forEach((card) => {
      const key = card.dataset.itemKey || "";
      const isSelected = selectedKeys.has(key);
      card.classList.toggle("selected-card", isSelected);
      const cb = card.querySelector(".card-select-cb");
      if (cb) cb.checked = isSelected;
    });
  }

  function toggleItemAt(index, shiftKey = false) {
    const items = getGalleryItems();
    const item = items[index];
    if (!item) return;
    const key = itemKey(item);
    const willSelect = !selectedKeys.has(key);

    if (shiftKey && lastCheckedIndex >= 0 && lastCheckedIndex < items.length) {
      const lo = Math.min(lastCheckedIndex, index);
      const hi = Math.max(lastCheckedIndex, index);
      for (let i = lo; i <= hi; i += 1) {
        const k = itemKey(items[i]);
        if (willSelect) selectedKeys.add(k);
        else selectedKeys.delete(k);
      }
    } else {
      if (willSelect) selectedKeys.add(key);
      else selectedKeys.delete(key);
    }
    lastCheckedIndex = index;
    updateBulkBar();
    syncCardVisuals();
  }

  function attachCardSelection(card, item, index) {
    const key = itemKey(item);
    card.dataset.itemKey = key;
    if (selectedKeys.has(key)) card.classList.add("selected-card");

    const badge = document.createElement("label");
    badge.className = "card-select-badge";
    badge.title = "Select image for batch delete";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "card-select-cb";
    cb.checked = selectedKeys.has(key);
    badge.addEventListener("click", (e) => {
      e.stopPropagation();
    });
    cb.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!selectMode) setSelectMode(true);
      toggleItemAt(index, e.shiftKey);
    });
    badge.appendChild(cb);
    const thumbWrap = card.querySelector(".thumb-wrap");
    if (thumbWrap) thumbWrap.appendChild(badge);
  }

  async function deleteSelectedBatch() {
    if (!selectedKeys.size) return;
    const datasetId = getCurrentDatasetId();
    if (!datasetId) return;

    const targets = Array.from(selectedKeys).map((k) => {
      const [split, filename] = k.split("\0");
      return { split, filename };
    });

    const msg =
      `Delete ${targets.length} ${targets.length === 1 ? "image" : "images"} and ` +
      "their YOLO label (.txt) files permanently? This cannot be undone.";
    if (!window.confirm(msg)) return;

    els.bulkDeleteBtn.disabled = true;
    try {
      const resp = await apiJson(`/api/datasets/${enc(datasetId)}/images/batch-delete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: targets }),
      });
      selectedKeys.clear();
      lastCheckedIndex = -1;
      setSelectMode(false);
      showToast(
        `Deleted ${resp.deleted_count} ${resp.deleted_count === 1 ? "image" : "images"}`
      );
      await onGalleryMutated();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
      updateBulkBar();
    }
  }

  async function deleteCurrentAnnotatorImage() {
    const ann = getAnnotatorState();
    if (!ann.active || !ann.meta) return;
    const { dataset_id: datasetId, split, filename } = ann.meta;
    const msg = `Delete "${filename}" and its YOLO label (.txt) permanently? This cannot be undone.`;
    if (!window.confirm(msg)) return;

    try {
      await apiJson(
        `/api/datasets/${enc(datasetId)}/splits/${enc(split)}/images/${enc(filename)}`,
        { method: "DELETE" }
      );
      showToast(`Deleted ${filename}`);
      await onAfterSingleDelete(ann.currentIndex);
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  }

  els.toggleSelectBtn.addEventListener("click", () => setSelectMode(!selectMode));
  els.bulkDoneBtn.addEventListener("click", () => setSelectMode(false));
  els.bulkClearBtn.addEventListener("click", () => {
    selectedKeys.clear();
    lastCheckedIndex = -1;
    updateBulkBar();
    syncCardVisuals();
  });
  els.bulkSelectAllBtn.addEventListener("click", () => {
    getGalleryItems().forEach((item) => selectedKeys.add(itemKey(item)));
    updateBulkBar();
    syncCardVisuals();
  });
  els.bulkDeleteBtn.addEventListener("click", deleteSelectedBatch);
  els.annotatorDeleteBtn.addEventListener("click", deleteCurrentAnnotatorImage);

  updateBulkBar();

  return {
    isSelectMode: () => selectMode,
    toggleItemAt,
    attachCardSelection,
    resetSelection: () => setSelectMode(false),
  };
}
