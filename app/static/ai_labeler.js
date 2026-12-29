import { createClassSelector } from "./ai_class_selector.js";
import { initMagnitudeSettings, setStatusBanner } from "./magnitude_settings.js";

export function initAiLabeler({ apiJson, showToast, getDatasets, getCurrentDatasetId, onOpenDataset }) {
  let pollTimer = null;
  let lastJob = null;

  const els = {
    openBtns: Array.from(document.querySelectorAll(".js-open-ai-label")),
    modal: document.getElementById("ai-label-modal"),
    closeBtn: document.getElementById("close-ai-label-btn"),
    connBanner: document.getElementById("ai-conn-banner"),
    datasetSelect: document.getElementById("ai-dataset-select"),
    splitSelect: document.getElementById("ai-split-select"),
    outputInput: document.getElementById("ai-output-input"),
    outputPreview: document.getElementById("ai-output-preview"),
    skipExistingInput: document.getElementById("ai-skip-existing"),
    maxInput: document.getElementById("ai-max-images-input"),
    classesLabel: document.getElementById("ai-classes-label"),
    classesAllBtn: document.getElementById("ai-classes-all-btn"),
    classesNoneBtn: document.getElementById("ai-classes-none-btn"),
    classesList: document.getElementById("ai-classes-list"),
    progressBox: document.getElementById("ai-progress-box"),
    progressStatus: document.getElementById("ai-progress-status"),
    progressCount: document.getElementById("ai-progress-count"),
    progressFill: document.getElementById("ai-progress-fill"),
    progressCurrent: document.getElementById("ai-progress-current"),
    progressBoxes: document.getElementById("ai-progress-boxes"),
    errorLog: document.getElementById("ai-error-log"),
    openSettingsBtn: document.getElementById("ai-open-settings-btn"),
    cancelBtn: document.getElementById("ai-cancel-btn"),
    startBtn: document.getElementById("ai-start-btn"),
    openResultBtn: document.getElementById("ai-open-result-btn"),
  };

  let classSelector = null;

  function updateStartButtonState() {
    const running = lastJob && lastJob.status === "running";
    const hasClasses = classSelector ? classSelector.count() > 0 : true;
    els.startBtn.disabled = running || !settings.isConnected() || !hasClasses;
  }

  function updateConnectionBanner() {
    const cfg = settings.getConfig();
    if (settings.isConnected()) {
      setStatusBanner(els.connBanner, `Connected model: ${cfg.modelName || cfg.model}`, "ok");
    } else {
      setStatusBanner(
        els.connBanner,
        "No Magnitude model connected. Click Configure Magnitude first.",
        "err"
      );
    }
    updateStartButtonState();
  }

  const settings = initMagnitudeSettings({
    apiJson,
    showToast,
    onConfigChange: updateConnectionBanner,
  });

  classSelector = createClassSelector({
    labelEl: els.classesLabel,
    listEl: els.classesList,
    allBtn: els.classesAllBtn,
    noneBtn: els.classesNoneBtn,
    onChange: updateStartButtonState,
  });

  function defaultOutputNameFor(datasetId) {
    const ds = getDatasets().find((d) => d.id === datasetId);
    const leaf = (ds ? ds.name : datasetId || "dataset").split("/").pop();
    return `${leaf}_ai`;
  }

  function updateOutputPreview() {
    const name = els.outputInput.value.trim() || defaultOutputNameFor(els.datasetSelect.value);
    els.outputPreview.textContent = `Saves YOLO dataset to datasets/annotated_dataset/${name}`;
  }

  function renderJobStatus(job) {
    lastJob = job;
    if (!job) {
      els.progressBox.classList.add("hidden");
      els.cancelBtn.classList.add("hidden");
      els.openResultBtn.classList.add("hidden");
      els.startBtn.disabled = !settings.isConnected();
      return;
    }

    els.progressBox.classList.remove("hidden");
    const pct = job.total > 0 ? Math.round((job.processed / job.total) * 100) : 0;
    els.progressFill.style.width = `${pct}%`;
    els.progressStatus.textContent = `Status: ${job.status.toUpperCase()}`;
    els.progressCount.textContent = `${job.processed} / ${job.total} (${pct}%)`;
    els.progressCurrent.textContent = job.current_image
      ? `Labeling: ${job.current_image}`
      : `Output: annotated_dataset/${job.output_name}`;
    const skippedPart = job.skipped ? ` · ${job.skipped} skipped` : "";
    els.progressBoxes.textContent = `${job.total_boxes} boxes${skippedPart} · ${job.failed} failed`;

    const errors = job.error ? [job.error, ...(job.recent_errors || [])] : job.recent_errors || [];
    if (errors.length) {
      els.errorLog.textContent = errors.join("\n");
      els.errorLog.classList.remove("hidden");
    } else {
      els.errorLog.classList.add("hidden");
    }

    const running = job.status === "running";
    updateStartButtonState();
    els.cancelBtn.classList.toggle("hidden", !running);
    const hasOutput = (job.succeeded || 0) + (job.skipped || 0) > 0;
    els.openResultBtn.classList.toggle("hidden", running || !hasOutput);
  }

  async function pollJobStatus() {
    try {
      const resp = await apiJson("/api/auto-label/status");
      renderJobStatus(resp.job);
      if (resp.job && resp.job.status === "running") {
        pollTimer = window.setTimeout(pollJobStatus, 1200);
      } else {
        pollTimer = null;
        if (resp.job && resp.job.status === "completed") {
          showToast(`AI labeling complete: ${resp.job.total_boxes} boxes saved.`);
        }
      }
    } catch {
      pollTimer = null;
    }
  }

  function startPolling() {
    if (pollTimer) window.clearTimeout(pollTimer);
    pollJobStatus();
  }

  function openModal() {
    const datasets = getDatasets();
    els.datasetSelect.innerHTML = "";
    for (const ds of datasets) {
      const opt = document.createElement("option");
      opt.value = ds.id;
      opt.textContent = `${ds.name} (${ds.total_images} imgs)`;
      els.datasetSelect.appendChild(opt);
    }
    const curId = getCurrentDatasetId();
    if (curId && datasets.some((d) => d.id === curId)) {
      els.datasetSelect.value = curId;
    }
    els.outputInput.value = defaultOutputNameFor(els.datasetSelect.value);
    updateOutputPreview();
    updateConnectionBanner();
    els.modal.classList.remove("hidden");
    startPolling();
  }

  els.openBtns.forEach((btn) => btn.addEventListener("click", openModal));
  els.closeBtn.addEventListener("click", () => els.modal.classList.add("hidden"));
  els.modal.addEventListener("click", (e) => {
    if (e.target === els.modal) els.modal.classList.add("hidden");
  });

  els.openSettingsBtn.addEventListener("click", () => {
    els.modal.classList.add("hidden");
    settings.open();
  });

  els.datasetSelect.addEventListener("change", () => {
    els.outputInput.value = defaultOutputNameFor(els.datasetSelect.value);
    updateOutputPreview();
  });
  els.outputInput.addEventListener("input", updateOutputPreview);

  els.startBtn.addEventListener("click", async () => {
    if (!settings.isConnected()) {
      settings.open();
      return;
    }
    const chosenClasses = classSelector.getSelected();
    if (!chosenClasses.length) {
      showToast("Select at least one target class.");
      return;
    }
    const cfg = settings.getConfig();
    const maxImages = Math.max(0, Number(els.maxInput.value) || 0);
    els.startBtn.disabled = true;
    try {
      const job = await apiJson("/api/auto-label/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: els.datasetSelect.value,
          base_url: cfg.baseUrl,
          model: cfg.model,
          api_key: cfg.apiKey,
          reasoning_effort: cfg.reasoningEffort,
          split: els.splitSelect.value,
          output_name: els.outputInput.value.trim(),
          max_images: maxImages,
          classes: chosenClasses,
          skip_existing: els.skipExistingInput ? els.skipExistingInput.checked : true,
        }),
      });
      renderJobStatus(job);
      startPolling();
    } catch (err) {
      showToast(`Auto-label failed to start: ${err.message}`);
      els.startBtn.disabled = false;
    }
  });

  els.cancelBtn.addEventListener("click", async () => {
    try {
      const resp = await apiJson("/api/auto-label/cancel", { method: "POST" });
      renderJobStatus(resp.job);
      showToast("Cancelling AI labeling...");
    } catch (err) {
      showToast(`Cancel failed: ${err.message}`);
    }
  });

  els.openResultBtn.addEventListener("click", async () => {
    if (!lastJob) return;
    els.modal.classList.add("hidden");
    await onOpenDataset(lastJob.output_dataset_id);
  });

  return {
    closeModals() {
      settings.close();
      els.modal.classList.add("hidden");
    },
  };
}
